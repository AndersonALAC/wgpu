//! Metal takes file URLs even though the HAL exchanges opaque bytes.
use alloc::{sync::Arc, vec::Vec};
use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_foundation::{NSArray, NSError, NSProcessInfo, NSString, NSURL};
use objc2_metal::{MTLBinaryArchive, MTLBinaryArchiveDescriptor, MTLDevice, MTLPipelineOption};
use parking_lot::{Mutex, RwLock};
use std::{
    path::Path,
    time::{Duration, Instant},
};

const MAX_SNAPSHOTS: usize = 16;

#[derive(Default)]
pub(super) struct StageOne {
    pub naga: Duration,
    pub library: Duration,
    // All Naga stages must hit for a render pipeline to count as a hit.
    pub air_hit: Option<bool>,
}

type Archive = ProtocolObject<dyn MTLBinaryArchive>;
#[derive(Debug)]
struct State {
    // Metal can reject re-packing a loaded archive with new render functions
    // ("expecting fragment stage"). Keep the original snapshots immutable.
    loaded: Vec<Retained<Archive>>,
    bytes: Vec<u8>,
    archive: Retained<Archive>,
    dirty: bool,
    retry: Option<Retained<Archive>>,
}

// Metal archives support use from multiple threads. Serialize mutations and snapshots.
unsafe impl Send for State {}
unsafe impl Sync for State {}

#[derive(Debug)]
struct Inner {
    state: RwLock<State>,
    serialize_lock: Mutex<()>,
}

#[derive(Debug)]
pub struct PipelineCache(Option<Arc<Inner>>);

fn url(path: &Path) -> Retained<NSURL> {
    NSURL::fileURLWithPath(&NSString::from_str(&path.to_string_lossy()))
}

pub(super) fn validation_key(device: &ProtocolObject<dyn MTLDevice>) -> [u8; 16] {
    let version = NSProcessInfo::processInfo().operatingSystemVersionString();
    let key = std::format!(
        "trackpaint-mtl-binary-archive-v1\0{}\0{}",
        device.name(),
        version
    );
    // FNV-1a 128, stable across processes and Rust releases.
    key.bytes()
        .fold(0x6c62272e07bb014262b821756295c58du128, |hash, b| {
            (hash ^ u128::from(b)).wrapping_mul(0x1000000000000000000013b)
        })
        .to_be_bytes()
}

impl PipelineCache {
    pub(super) fn new(device: &super::Device, data: Option<&[u8]>) -> Self {
        if !device.shared.private_caps.supports_binary_archives {
            return Self(None);
        }
        let open = |data: Option<&[u8]>| -> Result<_, std::io::Error> {
            let desc = MTLBinaryArchiveDescriptor::new();
            let temp;
            if let Some(data) = data {
                temp = tempfile::tempdir()?;
                let path = temp.path().join("archive");
                let staging = temp.path().join("staging");
                std::fs::write(&staging, data)?;
                std::fs::rename(staging, &path)?;
                desc.setUrl(Some(&url(&path)));
            }
            device
                .shared
                .device
                .newBinaryArchiveWithDescriptor_error(&desc)
                .map_err(|e| std::io::Error::other(std::format!("{e:?}")))
        };
        let Ok(archive) = open(None).map_err(|e| log::warn!("Metal archive unavailable: {e}"))
        else {
            return Self(None);
        };
        let mut state = State {
            loaded: Vec::new(),
            bytes: Vec::new(),
            archive,
            dirty: false,
            retry: None,
        };
        // Length-prefixed native snapshots, newest first. Bound the number of
        // libraries consulted per lookup across app upgrades.
        let mut data = data.unwrap_or_default();
        while !data.is_empty() && state.loaded.len() < MAX_SNAPSHOTS {
            let Some((len, rest)) = data.split_first_chunk::<8>() else {
                break;
            };
            let Ok(size) = usize::try_from(u64::from_le_bytes(*len)) else {
                break;
            };
            let Some((blob, rest)) = rest.split_at_checked(size) else {
                break;
            };
            match open(Some(blob)) {
                Ok(loaded) => {
                    state.loaded.push(loaded);
                    state.bytes.extend_from_slice(&data[..8 + size]);
                }
                Err(e) => log::warn!("Cannot open Metal archive: {e}"),
            }
            data = rest;
        }
        Self(Some(Arc::new(Inner {
            state: RwLock::new(state),
            serialize_lock: Mutex::new(()),
        })))
    }

    pub(super) fn data(&self) -> Option<Vec<u8>> {
        let inner = self.0.as_ref()?;
        let _serialize = inner.serialize_lock.lock();
        // Retry a failed snapshot before rotating any newer additions.
        let mut state = inner.state.write();
        loop {
            let retrying = state.retry.is_some();
            let snapshot = if let Some(snapshot) = state.retry.take() {
                snapshot
            } else if state.dirty {
                let fresh = state
                    .archive
                    .device()
                    .newBinaryArchiveWithDescriptor_error(&MTLBinaryArchiveDescriptor::new())
                    .map_err(|e| log::warn!("Cannot rotate Metal archive: {e:?}"))
                    .ok()?;
                state.dirty = false;
                core::mem::replace(&mut state.archive, fresh)
            } else {
                return Some(state.bytes.clone());
            };
            drop(state);

            let data = (|| {
                let temp = tempfile::tempdir()?;
                let path = temp.path().join("archive");
                snapshot
                    .serializeToURL_error(&url(&path))
                    .map_err(|e| std::io::Error::other(std::format!("{e:?}")))?;
                std::fs::read(path)
            })();
            let data = match data {
                Ok(data) => data,
                Err(e) => {
                    log::warn!("Metal archive save failed: {e}");
                    inner.state.write().retry = Some(snapshot);
                    return None;
                }
            };

            // Only data() accesses bytes. Keep large copies off the lookup lock.
            let previous = core::mem::take(&mut inner.state.write().bytes);
            let mut end = 0;
            for _ in 1..MAX_SNAPSHOTS {
                if end == previous.len() {
                    break;
                }
                let len = u64::from_le_bytes(previous[end..end + 8].try_into().unwrap());
                end += 8 + len as usize;
            }
            let mut output = Vec::with_capacity(8 + data.len() + end);
            output.extend_from_slice(&(data.len() as u64).to_le_bytes());
            output.extend_from_slice(&data);
            output.extend_from_slice(&previous[..end]);

            state = inner.state.write();
            state.loaded.insert(0, snapshot);
            state.loaded.truncate(MAX_SNAPSHOTS);
            state.bytes = output;
            if !retrying || !state.dirty {
                drop(state);
                return Some(inner.state.read().bytes.clone());
            }
        }
    }
}

impl super::Device {
    pub(super) fn archived<T>(
        &self,
        cache: Option<&PipelineCache>,
        kind: &str,
        label: Option<&str>,
        entry: &str,
        stage1: StageOne,
        attach: impl Fn(Option<&NSArray<Archive>>),
        add: impl Fn(&Archive) -> Result<(), Retained<NSError>>,
        create: impl Fn(MTLPipelineOption) -> Result<T, Retained<NSError>>,
    ) -> Result<T, Retained<NSError>> {
        let start = Instant::now();
        let mut archive_hit = None;
        let mut lookup = Duration::ZERO;
        let mut compile = Duration::ZERO;
        let mut record = Duration::ZERO;
        let state = cache.and_then(|c| c.0.as_ref()).map(|inner| &inner.state);
        let result = (|| {
            if let Some(state) = state {
                let read = state.read();
                let archives: Vec<_> = read
                    .loaded
                    .iter()
                    .chain(&read.retry)
                    .chain(core::iter::once(&read.archive))
                    .map(|archive| &**archive)
                    .collect();
                attach(Some(&NSArray::from_slice(&archives)));
                let hit = create(MTLPipelineOption::FailOnBinaryArchiveMiss);
                drop(read);
                lookup = start.elapsed();
                if let Ok(pso) = hit {
                    archive_hit = Some(true);
                    self.counters.archive_hits.add(1);
                    return Ok(pso);
                }
                archive_hit = Some(false);
            }

            // Compile without an archive or lock. Recording first can cause Metal
            // to perform the entire backend compilation under the write lock.
            let begin = Instant::now();
            attach(None);
            let pso = create(MTLPipelineOption::empty());
            compile = begin.elapsed();
            let pso = pso?;
            if let Some(state) = state {
                let begin = Instant::now();
                let mut write = state.write();
                let added = add(&write.archive);
                if added.is_ok() {
                    write.dirty = true;
                }
                drop(write);
                record = begin.elapsed();
                if let Err(e) = added {
                    log::warn!("Metal archive addition failed: {e:?}");
                }
            }
            Ok(pso)
        })();
        if archive_hit == Some(false) {
            self.counters.archive_misses.add(1);
        }
        tracing::info!(target:"trackpaint::shader_compile", event="metal-pipeline-compile",
            kind, label, entry, naga_ms=stage1.naga.as_secs_f64()*1000.,
            library_ms=stage1.library.as_secs_f64()*1000., air_hit=stage1.air_hit,
            stage2_lookup_ms=lookup.as_secs_f64()*1000.,
            stage2_compile_ms=compile.as_secs_f64()*1000.,
            stage2_record_ms=record.as_secs_f64()*1000.,
            stage2_pso_ms=start.elapsed().as_secs_f64()*1000., ?archive_hit);
        result
    }
}

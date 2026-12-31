//! Metal takes file URLs even though the HAL exchanges opaque bytes.
use alloc::{sync::Arc, vec::Vec};
use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_foundation::{NSArray, NSError, NSProcessInfo, NSString, NSURL};
use objc2_metal::{MTLBinaryArchive, MTLBinaryArchiveDescriptor, MTLDevice, MTLPipelineOption};
use parking_lot::{Mutex, RwLock};
use std::{
    fs,
    io::{self, Read},
    path::{Path, PathBuf},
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
const MAX_TOTAL_BYTES: u64 = 128 * 1024 * 1024;
const PREFIX: &str = "trackpaint-mtl-archive-";

#[derive(Debug)]
struct Snapshot {
    archive: Retained<Archive>,
    path: PathBuf,
    len: u64,
}

fn eviction(lengths: impl ExactSizeIterator<Item = u64> + DoubleEndedIterator) -> Option<usize> {
    let count = lengths.len();
    if count > MAX_SNAPSHOTS {
        return lengths
            .enumerate()
            .skip(1)
            .rev()
            .min_by_key(|&(_, len)| len)
            .map(|(i, _)| i);
    }
    (count > 1 && lengths.sum::<u64>() > MAX_TOTAL_BYTES).then(|| count - 1)
}

fn sweep(root: &Path) {
    for entry in fs::read_dir(root).into_iter().flatten().flatten() {
        if !entry.file_name().to_string_lossy().starts_with(PREFIX)
            || !entry.file_type().is_ok_and(|t| t.is_dir())
            || !entry
                .metadata()
                .and_then(|m| m.modified())
                .ok()
                .and_then(|t| t.elapsed().ok())
                .is_some_and(|age| age.as_secs() > 86400)
        {
            continue;
        }
        // A suspended process can still own an old directory.
        match fs::File::open(entry.path().join("active")) {
            Ok(file) => {
                if file.try_lock().is_ok() {
                    let _ = fs::remove_dir_all(entry.path());
                }
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                let _ = fs::remove_dir_all(entry.path());
            }
            _ => {}
        }
    }
}

fn snapshot_dir() -> io::Result<(tempfile::TempDir, fs::File)> {
    sweep(&std::env::temp_dir());
    let dir = tempfile::Builder::new().prefix(PREFIX).tempdir()?;
    let lease = fs::File::create(dir.path().join("active"))?;
    lease.try_lock()?;
    Ok((dir, lease))
}

fn publish(
    dir: &Path,
    seq: u64,
    write: impl FnOnce(&Path) -> io::Result<()>,
) -> io::Result<(PathBuf, u64)> {
    let staging = dir.join(std::format!("staging-{seq}.metallib"));
    let path = dir.join(std::format!("snap-{seq}.metallib"));
    write(&staging)?;
    let len = fs::metadata(&staging)?.len();
    fs::rename(staging, &path)?;
    Ok((path, len))
}

fn assemble(files: &[(PathBuf, u64)]) -> io::Result<Vec<u8>> {
    let mut bytes = Vec::with_capacity(files.iter().map(|(_, n)| 8 + *n as usize).sum());
    for (path, len) in files {
        bytes.extend(len.to_le_bytes());
        let start = bytes.len();
        fs::File::open(path)?.take(*len).read_to_end(&mut bytes)?;
        if bytes.len() - start != *len as usize {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
    }
    Ok(bytes)
}

#[derive(Debug)]
struct State {
    // Metal can reject re-packing a loaded archive with new render functions
    // ("expecting fragment stage"). Keep the original snapshots immutable.
    loaded: Vec<Snapshot>,
    next_seq: u64,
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
    snap_dir: tempfile::TempDir,
    _lease: fs::File,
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
        let Ok((snap_dir, lease)) =
            snapshot_dir().map_err(|e| log::warn!("Metal snapshot directory: {e}"))
        else {
            return Self(None);
        };
        let open = |path: Option<&Path>| {
            let desc = MTLBinaryArchiveDescriptor::new();
            if let Some(path) = path {
                desc.setUrl(Some(&url(path)));
            }
            device
                .shared
                .device
                .newBinaryArchiveWithDescriptor_error(&desc)
                .map_err(|e| io::Error::other(std::format!("{e:?}")))
        };
        let Ok(archive) = open(None).map_err(|e| log::warn!("Metal archive unavailable: {e}"))
        else {
            return Self(None);
        };
        let mut state = State {
            loaded: Vec::new(),
            next_seq: 0,
            archive,
            dirty: false,
            retry: None,
        };
        // Length-prefixed native snapshots, newest first. Bound the number of
        // libraries consulted per lookup across app upgrades.
        let mut data = data.unwrap_or_default();
        let mut total = 0;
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
            if size == 0 || (total > 0 && total + size as u64 > MAX_TOTAL_BYTES) {
                break;
            }
            let seq = state.next_seq;
            state.next_seq += 1;
            match publish(snap_dir.path(), seq, |p| fs::write(p, blob)).and_then(|(path, len)| {
                let archive = open(Some(&path)).inspect_err(|_| {
                    let _ = fs::remove_file(&path);
                })?;
                Ok(Snapshot { archive, path, len })
            }) {
                Ok(snapshot) => {
                    total += snapshot.len;
                    state.loaded.push(snapshot);
                }
                Err(e) => log::warn!("Cannot open Metal archive: {e}"),
            }
            data = rest;
        }
        Self(Some(Arc::new(Inner {
            state: RwLock::new(state),
            serialize_lock: Mutex::new(()),
            snap_dir,
            _lease: lease,
        })))
    }

    pub(super) fn data(&self) -> Option<Vec<u8>> {
        let inner = self.0.as_ref()?;
        let _serialize = inner.serialize_lock.lock();
        // Retry a failed snapshot before rotating any newer additions.
        loop {
            let mut state = inner.state.write();
            let retrying = state.retry.is_some();
            let archive = if let Some(retry) = state.retry.take() {
                retry
            } else if state.dirty {
                let device = state.archive.device();
                drop(state);
                let fresh = device
                    .newBinaryArchiveWithDescriptor_error(&MTLBinaryArchiveDescriptor::new())
                    .map_err(|e| log::warn!("Cannot rotate Metal archive: {e:?}"))
                    .ok()?;
                state = inner.state.write();
                state.dirty = false;
                core::mem::replace(&mut state.archive, fresh)
            } else {
                break;
            };
            let seq = state.next_seq;
            state.next_seq += 1;
            drop(state);
            let result = publish(inner.snap_dir.path(), seq, |path| {
                archive
                    .serializeToURL_error(&url(path))
                    .map_err(|e| io::Error::other(std::format!("{e:?}")))
            });
            let (path, len) = match result {
                Ok(file) => file,
                Err(e) => {
                    log::warn!("Metal archive save failed: {e}");
                    inner.state.write().retry = Some(archive);
                    return None;
                }
            };
            let mut retired = Vec::new();
            let mut state = inner.state.write();
            state.loaded.insert(0, Snapshot { archive, path, len });
            while let Some(i) = eviction(state.loaded.iter().map(|s| s.len)) {
                retired.push(state.loaded.remove(i));
            }
            let rotate_again = retrying && state.dirty;
            drop(state);
            for Snapshot { archive, path, .. } in retired {
                drop(archive);
                let _ = fs::remove_file(path);
            }
            if !rotate_again {
                break;
            }
        }
        // serialize_lock pins the files while lookups and additions continue.
        let files: Vec<_> = inner
            .state
            .read()
            .loaded
            .iter()
            .map(|s| (s.path.clone(), s.len))
            .collect();
        assemble(&files)
            .map_err(|e| log::warn!("Cannot read Metal snapshots: {e}"))
            .ok()
    }
}

#[test]
fn retention() {
    let mut sizes = alloc::vec![1000];
    for n in 1..=32 {
        sizes.insert(0, n);
        while let Some(i) = eviction(sizes.iter().copied()) {
            sizes.remove(i);
        }
        assert_eq!(sizes.last(), Some(&1000));
        assert_eq!(sizes[0], n);
    }
    assert_eq!(sizes.len(), 16);
    assert_eq!(eviction([MAX_TOTAL_BYTES, 1].into_iter()), Some(1));
    assert_eq!(eviction([MAX_TOTAL_BYTES + 1].into_iter()), None);
}
#[test]
fn file_lifetime() {
    let (dir, _lease) = snapshot_dir().unwrap();
    let file = publish(dir.path(), 0, |p| fs::write(p, b"abc")).unwrap();
    assert!(file.0.exists());
    assert_eq!(
        assemble(core::slice::from_ref(&file)).unwrap(),
        b"\x03\0\0\0\0\0\0\0abc"
    );
    drop(dir);
    assert!(!file.0.exists());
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
                    .map(|snapshot| &snapshot.archive)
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

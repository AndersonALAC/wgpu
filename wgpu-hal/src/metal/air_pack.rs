//! TrackPaint AIR libraries keyed by the exact unsalted Naga output.
use alloc::{string::ToString, vec::Vec};
use sha2::{Digest, Sha256};
use std::{
    env, fs,
    io::{self, Write},
    path::{Path, PathBuf},
    sync::OnceLock,
};

const HEADER: usize = 12;
const ENTRY: usize = 44;

struct PrecompiledAirPack(Vec<u8>);

impl PrecompiledAirPack {
    fn parse(bytes: Vec<u8>) -> Option<Self> {
        if bytes.get(..8)? != b"TPAR0001" {
            return None;
        }
        let count = u32::from_le_bytes(bytes.get(8..HEADER)?.try_into().ok()?) as usize;
        let mut end = HEADER.checked_add(count.checked_mul(ENTRY)?)?;
        let mut previous = None;
        for row in bytes.get(HEADER..end)?.chunks_exact(ENTRY) {
            let key = &row[..32];
            if previous.is_some_and(|p| p >= key) {
                return None;
            }
            previous = Some(key);
            let offset = usize::try_from(u64::from_le_bytes(row[32..40].try_into().ok()?)).ok()?;
            let len = u32::from_le_bytes(row[40..].try_into().ok()?) as usize;
            if offset != end || len == 0 {
                return None;
            }
            end = offset.checked_add(len)?;
        }
        (end == bytes.len()).then_some(Self(bytes))
    }

    fn lookup(&self, key: &[u8; 32]) -> Option<&[u8]> {
        // parse validated every row and payload before publishing this immutable buffer.
        let count = u32::from_le_bytes(self.0[8..HEADER].try_into().ok()?) as usize;
        let (rows, _) = self.0[HEADER..HEADER + count * ENTRY].as_chunks::<ENTRY>();
        let row = &rows[rows.binary_search_by(|r| r[..32].cmp(key)).ok()?];
        let start = u64::from_le_bytes(row[32..40].try_into().ok()?) as usize;
        let len = u32::from_le_bytes(row[40..].try_into().ok()?) as usize;
        Some(&self.0[start..start + len])
    }
}

fn pack_path() -> Option<PathBuf> {
    if let Some(path) = env::var_os("TRACKPAINT_METAL_AIR_PACK").filter(|s| !s.is_empty()) {
        return Some(path.into());
    }
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    {
        use objc2_foundation::{ns_string, NSBundle};
        let bundle = NSBundle::mainBundle();
        if let Some(path) = bundle.pathForResource_ofType(
            Some(ns_string!("trackpaint-precompiled-air")),
            Some(ns_string!("pack")),
        ) {
            return Some(path.to_string().into());
        }
        #[cfg(target_os = "macos")]
        if !bundle.bundlePath().to_string().ends_with(".app") {
            for root in [env::current_exe(), env::current_dir()]
                .into_iter()
                .flatten()
            {
                for parent in root.ancestors() {
                    let path =
                        parent.join("artifacts/metal-air/trackpaint-precompiled-air-macosx.pack");
                    if path.is_file() {
                        return Some(path);
                    }
                }
            }
        }
    }
    None
}

fn dump(dir: &Path, key: &[u8; 32], source: &[u8]) -> io::Result<()> {
    let mut name = alloc::string::String::with_capacity(70);
    for byte in key {
        use core::fmt::Write;
        write!(name, "{byte:02x}").unwrap();
    }
    name.push_str(".metal");
    let path = dir.join(name);
    if path.exists() {
        return Ok(());
    }
    fs::create_dir_all(dir)?;
    let mut file = tempfile::NamedTempFile::new_in(dir)?;
    file.write_all(source)?;
    match file.persist_noclobber(path) {
        Ok(_) => Ok(()),
        Err(e) if e.error.kind() == io::ErrorKind::AlreadyExists => Ok(()),
        Err(e) => Err(e.error),
    }
}

pub(super) fn library(source: &[u8]) -> Option<&'static [u8]> {
    static PACK: OnceLock<Option<PrecompiledAirPack>> = OnceLock::new();
    let key = Sha256::digest(source).into();
    if let Some(dir) = env::var_os("TRACKPAINT_DUMP_METAL_MSL_DIR").filter(|s| !s.is_empty()) {
        if let Err(e) = dump(Path::new(&dir), &key, source) {
            log::warn!("Metal source harvest failed: {e}");
        }
    }
    if env::var("TRACKPAINT_COLD_SHADER_CACHE").as_deref() == Ok("1")
        || env::var_os("TRACKPAINT_METAL_SHADER_CACHE_SALT").is_some_and(|s| !s.is_empty())
    {
        return None;
    }
    PACK.get_or_init(|| PrecompiledAirPack::parse(fs::read(pack_path()?).ok()?))
        .as_ref()?
        .lookup(&key)
}

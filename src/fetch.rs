//! Downloads the parquet files of a task into a cache outside the repository (F2).
//!
//! The cache holds each file at `<cache>/<repository>/<revision>/<path>`. A file is used only
//! when its SHA-256 matches the one the task definition fixes, so a cache that is complete
//! runs without the network.

use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};

use crate::bail;
use crate::error::{Context, Error, ErrorKind, Result};
use crate::task::{FileRef, Task};

/// The environment variable that moves the cache.
pub const CACHE_ENV: &str = "JMTEB_RUST_CACHE";
/// The Hugging Face endpoint, as the Hugging Face tools name it.
pub const ENDPOINT_ENV: &str = "HF_ENDPOINT";
/// The endpoint when `HF_ENDPOINT` is not set.
pub const DEFAULT_ENDPOINT: &str = "https://huggingface.co";

/// The cache folder: `option`, then `JMTEB_RUST_CACHE`, then the cache folder of the user
/// (`%LOCALAPPDATA%jmteb-rust`, `$XDG_CACHE_HOME/jmteb-rust` or `~/.cache/jmteb-rust`, or
/// `~/Library/Caches/jmteb-rust`).
pub fn cache_dir(option: Option<&Path>) -> Result<PathBuf> {
    if let Some(path) = option {
        return Ok(path.to_owned());
    }
    if let Some(path) = std::env::var_os(CACHE_ENV).filter(|value| !value.is_empty()) {
        return Ok(PathBuf::from(path));
    }
    let env = |name: &str| {
        std::env::var_os(name)
            .filter(|value| !value.is_empty())
            .map(PathBuf::from)
    };
    let base = if cfg!(windows) {
        env("LOCALAPPDATA")
    } else if cfg!(target_os = "macos") {
        env("HOME").map(|home| home.join("Library").join("Caches"))
    } else {
        env("XDG_CACHE_HOME").or_else(|| env("HOME").map(|home| home.join(".cache")))
    };
    match base {
        Some(base) => Ok(base.join("jmteb-rust")),
        None => bail!(
            Other,
            "Could not find a cache folder. Set {CACHE_ENV} or pass --cache-dir."
        ),
    }
}

/// The Hugging Face endpoint: `HF_ENDPOINT`, or [`DEFAULT_ENDPOINT`].
pub fn endpoint() -> String {
    std::env::var(ENDPOINT_ENV)
        .ok()
        .filter(|value| !value.is_empty())
        .unwrap_or_else(|| DEFAULT_ENDPOINT.to_owned())
}

/// Where a file of a task sits in the cache.
pub fn cached_path(cache: &Path, task: &Task, file: &FileRef) -> PathBuf {
    let mut path = cache.to_owned();
    for part in task.repository.split('/') {
        path.push(part);
    }
    path.push(&task.revision);
    for part in file.path.split('/') {
        path.push(part);
    }
    path
}

/// The SHA-256 of a file, in lower-case hex.
pub fn sha256_file(path: &Path) -> Result<String> {
    let mut file = File::open(path).context(path.display())?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0; 1 << 16];
    loop {
        let read = file.read(&mut buffer).context(path.display())?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    Ok(hex(&hasher.finalize()))
}

/// Bytes as lower-case hex.
fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// How a file was obtained.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Origin {
    /// The cache had the file with the expected hash.
    Cache,
    /// The file was downloaded and its hash checked.
    Downloaded,
    /// Another file of the task with the same hash was in the cache, and was linked or copied.
    /// The splits of MLDR share one corpus this way.
    Reused,
}

/// Makes sure `file` is in the cache with the expected hash, downloading it when it is not.
/// With `offline`, a missing file is an error instead.
pub fn ensure(
    cache: &Path,
    endpoint: &str,
    task: &Task,
    file: &FileRef,
    offline: bool,
) -> Result<(PathBuf, Origin)> {
    let path = cached_path(cache, task, file);
    if path.is_file() {
        let actual = sha256_file(&path)?;
        if actual == file.sha256 {
            return Ok((path, Origin::Cache));
        }
        if offline {
            bail!(
                HashMismatch,
                "{}: the cached file has SHA-256 {actual}, not {}. Run without --offline to download it again.",
                path.display(),
                file.sha256
            );
        }
        eprintln!(
            "{}: the cached file has SHA-256 {actual}, not {}. Downloading it again.",
            path.display(),
            file.sha256
        );
    }
    if let Some(source) = same_content(cache, task, file, &path)? {
        reuse(&source, &path)?;
        return Ok((path, Origin::Reused));
    }
    if offline {
        bail!(
            NotCached,
            "{} {} is not in the cache ({}). Run without --offline to download it.",
            task.name,
            file.path,
            path.display()
        );
    }
    let url = task.url(endpoint, file);
    download(&url, &path, file).context(format!("{} {}", task.name, file.path))?;
    Ok((path, Origin::Downloaded))
}

/// Another cached file of the task with the hash of `file`, checked.
fn same_content(cache: &Path, task: &Task, file: &FileRef, path: &Path) -> Result<Option<PathBuf>> {
    let mut seen = Vec::new();
    for split in &task.splits {
        for other in [&split.corpus, &split.queries, &split.qrels] {
            let candidate = cached_path(cache, task, other);
            if other.sha256 != file.sha256 || candidate == path || seen.contains(&candidate) {
                continue;
            }
            seen.push(candidate.clone());
            if candidate.is_file() && sha256_file(&candidate)? == file.sha256 {
                return Ok(Some(candidate));
            }
        }
    }
    Ok(None)
}

/// Puts `source` at `path` as a hard link, or as a copy where links are not possible.
fn reuse(source: &Path, path: &Path) -> Result<()> {
    let parent = path.parent().expect("a cached path has a parent");
    fs::create_dir_all(parent).context(parent.display())?;
    if path.exists() {
        fs::remove_file(path).context(path.display())?;
    }
    if fs::hard_link(source, path).is_err() {
        let partial = path.with_extension("parquet.part");
        fs::copy(source, &partial).context(path.display())?;
        fs::rename(&partial, path).context(path.display())?;
    }
    Ok(())
}

fn download(url: &str, path: &Path, file: &FileRef) -> Result<()> {
    let parent = path.parent().expect("a cached path has a parent");
    fs::create_dir_all(parent).context(parent.display())?;
    let partial = path.with_extension("parquet.part");
    eprintln!("Downloading {url} ({} bytes)", file.size);
    let mut response = ureq::get(url)
        .header(
            "User-Agent",
            concat!("jmteb-rust/", env!("CARGO_PKG_VERSION")),
        )
        .call()
        .context(url)?;
    let mut reader = response.body_mut().as_reader();
    let mut output = File::create(&partial).context(partial.display())?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0; 1 << 16];
    let mut size = 0u64;
    loop {
        let read = match reader.read(&mut buffer) {
            Ok(read) => read,
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            Err(error) => return Err(Error::wrap(ErrorKind::Network, url, Box::new(error))),
        };
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
        output
            .write_all(&buffer[..read])
            .context(partial.display())?;
        size += read as u64;
    }
    output.sync_all().context(partial.display())?;
    drop(output);
    let actual = hex(&hasher.finalize());
    if actual != file.sha256 || size != file.size {
        let _ = fs::remove_file(&partial);
        bail!(
            HashMismatch,
            "The downloaded file has SHA-256 {actual} and {size} bytes, not {} and {} bytes.",
            file.sha256,
            file.size
        );
    }
    fs::rename(&partial, path).context(path.display())?;
    Ok(())
}

//! Reader for the safetensors format: an 8-byte little-endian header length,
//! a JSON header mapping tensor names to dtype, shape and byte offsets, then
//! the raw tensor data.
//!
//! Only the header is parsed up front. Tensor bytes are read on demand, so a
//! 7.75 GB file is never held in memory at once.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use serde::Deserialize;

use crate::error::{Error, Result};

/// Largest header accepted. Real headers are a few hundred KB at most.
const MAX_HEADER_BYTES: u64 = 100 * 1024 * 1024;

/// Element type of a tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dtype {
    F32,
    F16,
    BF16,
    I64,
    I32,
    U8,
    Bool,
}

impl Dtype {
    /// Bytes per element.
    pub fn size(self) -> usize {
        match self {
            Dtype::F32 | Dtype::I32 => 4,
            Dtype::F16 | Dtype::BF16 => 2,
            Dtype::I64 => 8,
            Dtype::U8 | Dtype::Bool => 1,
        }
    }

    fn parse(s: &str) -> Option<Dtype> {
        Some(match s {
            "F32" => Dtype::F32,
            "F16" => Dtype::F16,
            "BF16" => Dtype::BF16,
            "I64" => Dtype::I64,
            "I32" => Dtype::I32,
            "U8" => Dtype::U8,
            "BOOL" => Dtype::Bool,
            _ => return None,
        })
    }
}

/// One tensor's metadata. `start` and `end` are byte offsets from the start of
/// the data section, `end` exclusive.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorInfo {
    pub name: String,
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    pub start: u64,
    pub end: u64,
}

impl TensorInfo {
    /// Number of elements.
    pub fn numel(&self) -> u64 {
        self.shape.iter().map(|&d| d as u64).product()
    }
}

/// Parsed header of one safetensors file, plus the path to read tensor data from.
#[derive(Debug, Clone)]
pub struct Header {
    path: PathBuf,
    /// Byte offset of the data section in the file.
    data_start: u64,
    /// Total file size in bytes.
    file_len: u64,
    tensors: Vec<TensorInfo>,
}

#[derive(Deserialize)]
struct RawTensor {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [u64; 2],
}

impl Header {
    /// Reads and validates the header. Fails on truncated files, unknown
    /// dtypes, and offsets that point outside the data section.
    pub fn read(path: &Path) -> Result<Header> {
        let file_err = |e: std::io::Error| Error::Io(e);
        let mut f = File::open(path).map_err(file_err)?;
        let file_len = f.metadata().map_err(file_err)?.len();
        let bad = |why: String| Error::Model(format!("{}: {why}", path.display()));

        if file_len < 8 {
            return Err(bad("file shorter than the 8-byte header length".into()));
        }
        let mut len_buf = [0u8; 8];
        f.read_exact(&mut len_buf).map_err(file_err)?;
        let header_len = u64::from_le_bytes(len_buf);
        if header_len == 0 || header_len > MAX_HEADER_BYTES || 8 + header_len > file_len {
            return Err(bad(format!("implausible header length {header_len}")));
        }
        let mut json = vec![0u8; header_len as usize];
        f.read_exact(&mut json).map_err(file_err)?;
        let raw: serde_json::Map<String, serde_json::Value> =
            serde_json::from_slice(&json).map_err(|e| bad(format!("header is not JSON: {e}")))?;

        let data_start = 8 + header_len;
        let data_len = file_len - data_start;
        let mut tensors = Vec::with_capacity(raw.len());
        for (name, value) in raw {
            if name == "__metadata__" {
                continue;
            }
            let t: RawTensor = serde_json::from_value(value)
                .map_err(|e| bad(format!("tensor '{name}': {e}")))?;
            let dtype = Dtype::parse(&t.dtype)
                .ok_or_else(|| bad(format!("tensor '{name}': unsupported dtype {}", t.dtype)))?;
            let [start, end] = t.data_offsets;
            let numel: u64 = t.shape.iter().map(|&d| d as u64).product();
            if end < start || end > data_len {
                return Err(bad(format!("tensor '{name}': offsets outside the data section")));
            }
            if end - start != numel * dtype.size() as u64 {
                return Err(bad(format!(
                    "tensor '{name}': {} bytes for shape {:?} {:?}",
                    end - start,
                    t.shape,
                    dtype
                )));
            }
            tensors.push(TensorInfo {
                name,
                dtype,
                shape: t.shape,
                start,
                end,
            });
        }
        tensors.sort_by(|a, b| a.name.cmp(&b.name));
        Ok(Header {
            path: path.to_path_buf(),
            data_start,
            file_len,
            tensors,
        })
    }

    /// All tensors, sorted by name.
    pub fn tensors(&self) -> &[TensorInfo] {
        &self.tensors
    }

    /// Looks up one tensor by exact name.
    pub fn get(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors
            .binary_search_by(|t| t.name.as_str().cmp(name))
            .ok()
            .map(|i| &self.tensors[i])
    }

    /// Total parameter count across all tensors.
    pub fn total_params(&self) -> u64 {
        self.tensors.iter().map(TensorInfo::numel).sum()
    }

    /// Bytes of tensor data in the file.
    pub fn data_bytes(&self) -> u64 {
        self.file_len - self.data_start
    }

    /// Reads `len` bytes of one tensor, starting `offset` bytes into it.
    pub fn read_range(&self, t: &TensorInfo, offset: u64, len: usize) -> Result<Vec<u8>> {
        let mut f = File::open(&self.path)?;
        f.seek(SeekFrom::Start(self.data_start + t.start + offset))?;
        let mut buf = vec![0u8; len];
        f.read_exact(&mut buf)?;
        Ok(buf)
    }

    /// Reads one tensor's raw little-endian bytes.
    pub fn read_bytes(&self, t: &TensorInfo) -> Result<Vec<u8>> {
        let mut f = File::open(&self.path)?;
        f.seek(SeekFrom::Start(self.data_start + t.start))?;
        let mut buf = vec![0u8; (t.end - t.start) as usize];
        f.read_exact(&mut buf)?;
        Ok(buf)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Builds a tiny safetensors file in the scratch area of the target directory.
    fn write_fixture(name: &str, header_json: &str, data: &[u8]) -> PathBuf {
        let dir = std::env::temp_dir().join("tpt-microdrama-safetensors-tests");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(name);
        let mut bytes = (header_json.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header_json.as_bytes());
        bytes.extend_from_slice(data);
        std::fs::write(&path, bytes).unwrap();
        path
    }

    #[test]
    fn parses_header_and_reads_tensor_bytes() {
        let json = r#"{"__metadata__":{"format":"pt"},
            "a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},
            "b":{"dtype":"BF16","shape":[1,3],"data_offsets":[8,14]}}"#;
        let data: Vec<u8> = (0u8..14).collect();
        let path = write_fixture("parses.safetensors", json, &data);
        let h = Header::read(&path).unwrap();
        assert_eq!(h.tensors().len(), 2);
        assert_eq!(h.total_params(), 5);
        let b = h.get("b").unwrap();
        assert_eq!(b.dtype, Dtype::BF16);
        assert_eq!(b.shape, vec![1, 3]);
        assert_eq!(h.read_bytes(b).unwrap(), data[8..14].to_vec());
        assert!(h.get("missing").is_none());
    }

    #[test]
    fn rejects_offsets_past_the_data() {
        let json = r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#;
        let path = write_fixture("short.safetensors", json, &[0u8; 4]);
        assert!(Header::read(&path).is_err());
    }

    #[test]
    fn rejects_size_mismatch() {
        let json = r#"{"a":{"dtype":"F32","shape":[3],"data_offsets":[0,8]}}"#;
        let path = write_fixture("mismatch.safetensors", json, &[0u8; 8]);
        assert!(Header::read(&path).is_err());
    }

    #[test]
    fn rejects_unknown_dtype() {
        let json = r#"{"a":{"dtype":"F8_E4M3","shape":[1],"data_offsets":[0,1]}}"#;
        let path = write_fixture("dtype.safetensors", json, &[0u8; 1]);
        assert!(Header::read(&path).is_err());
    }
}

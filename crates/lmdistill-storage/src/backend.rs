use lmdistill_core::{Error, Result};
use sled::{Db, Tree};
use std::path::Path;

/// Storage backend trait
pub trait StorageBackend: Send + Sync {
    fn get(&self, tree: &str, key: &[u8]) -> Result<Option<Vec<u8>>>;
    fn set(&self, tree: &str, key: &[u8], value: &[u8]) -> Result<()>;
    fn delete(&self, tree: &str, key: &[u8]) -> Result<()>;
    fn scan(&self, tree: &str, prefix: &[u8]) -> Result<Vec<(Vec<u8>, Vec<u8>)>>;
    fn flush(&self) -> Result<()>;
}

/// Sled-based storage backend
pub struct SledBackend {
    db: Db,
}

impl SledBackend {
    pub fn new<P: AsRef<Path>>(path: P) -> Result<Self> {
        let db = sled::open(path)
            .map_err(|e| Error::StorageError(format!("Failed to open sled db: {}", e)))?;
        Ok(Self { db })
    }

    fn get_tree(&self, name: &str) -> Result<Tree> {
        self.db
            .open_tree(name)
            .map_err(|e| Error::StorageError(format!("Failed to open tree {}: {}", name, e)))
    }
}

impl StorageBackend for SledBackend {
    fn get(&self, tree: &str, key: &[u8]) -> Result<Option<Vec<u8>>> {
        let tree = self.get_tree(tree)?;
        tree.get(key)
            .map_err(|e| Error::StorageError(format!("Failed to get key: {}", e)))?
            .map(|v| Ok(v.to_vec()))
            .transpose()
    }

    fn set(&self, tree: &str, key: &[u8], value: &[u8]) -> Result<()> {
        let tree = self.get_tree(tree)?;
        tree.insert(key, value)
            .map_err(|e| Error::StorageError(format!("Failed to set key: {}", e)))?;
        Ok(())
    }

    fn delete(&self, tree: &str, key: &[u8]) -> Result<()> {
        let tree = self.get_tree(tree)?;
        tree.remove(key)
            .map_err(|e| Error::StorageError(format!("Failed to delete key: {}", e)))?;
        Ok(())
    }

    fn scan(&self, tree: &str, prefix: &[u8]) -> Result<Vec<(Vec<u8>, Vec<u8>)>> {
        let tree = self.get_tree(tree)?;
        let mut results = Vec::new();

        for item in tree.scan_prefix(prefix) {
            let (k, v) = item
                .map_err(|e| Error::StorageError(format!("Failed to scan: {}", e)))?;
            results.push((k.to_vec(), v.to_vec()));
        }

        Ok(results)
    }

    fn flush(&self) -> Result<()> {
        self.db
            .flush()
            .map_err(|e| Error::StorageError(format!("Failed to flush: {}", e)))?;
        Ok(())
    }
}

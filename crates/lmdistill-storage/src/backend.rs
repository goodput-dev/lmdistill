use lmdistill_core::{Error, Result};
use sled::{Db, Tree};
use std::path::Path;

/// Storage backend trait
pub trait StorageBackend: Send + Sync {
    /// Get a value by key
    fn get(&self, tree: &str, key: &[u8]) -> Result<Option<Vec<u8>>>;

    /// Set a key-value pair
    fn set(&self, tree: &str, key: &[u8], value: &[u8]) -> Result<()>;

    /// Delete a key
    fn delete(&self, tree: &str, key: &[u8]) -> Result<()>;

    /// Scan all keys with a prefix, returning key-value pairs
    fn scan(&self, tree: &str, prefix: &[u8]) -> Result<Vec<(Vec<u8>, Vec<u8>)>>;

    /// Count keys with a prefix (more efficient than scan for counting)
    fn count_keys(&self, tree: &str, prefix: &[u8]) -> Result<usize>;

    /// Scan keys only (without values) for memory efficiency
    fn scan_keys(&self, tree: &str, prefix: &[u8]) -> Result<Vec<Vec<u8>>>;

    /// Check if a key exists
    fn exists(&self, tree: &str, key: &[u8]) -> Result<bool>;

    /// Flush pending writes to disk
    fn flush(&self) -> Result<()>;

    /// Get approximate size of tree in bytes
    fn tree_size(&self, tree: &str) -> Result<u64>;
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

    fn count_keys(&self, tree: &str, prefix: &[u8]) -> Result<usize> {
        let tree = self.get_tree(tree)?;
        let mut count = 0;

        // Iterate keys only (more efficient than loading values)
        for item in tree.scan_prefix(prefix) {
            item.map_err(|e| Error::StorageError(format!("Failed to count: {}", e)))?;
            count += 1;
        }

        Ok(count)
    }

    fn scan_keys(&self, tree: &str, prefix: &[u8]) -> Result<Vec<Vec<u8>>> {
        let tree = self.get_tree(tree)?;
        let mut keys = Vec::new();

        for item in tree.scan_prefix(prefix) {
            let (k, _) = item
                .map_err(|e| Error::StorageError(format!("Failed to scan keys: {}", e)))?;
            keys.push(k.to_vec());
        }

        Ok(keys)
    }

    fn exists(&self, tree: &str, key: &[u8]) -> Result<bool> {
        let tree = self.get_tree(tree)?;
        tree.contains_key(key)
            .map_err(|e| Error::StorageError(format!("Failed to check key existence: {}", e)))
    }

    fn flush(&self) -> Result<()> {
        self.db
            .flush()
            .map_err(|e| Error::StorageError(format!("Failed to flush: {}", e)))?;
        Ok(())
    }

    fn tree_size(&self, tree: &str) -> Result<u64> {
        let tree = self.get_tree(tree)?;
        // sled doesn't provide exact size, we use len as approximation
        // Each entry is roughly key_size + value_size + overhead
        let count = tree.len();
        // Estimate ~1KB per entry on average
        Ok(count as u64 * 1024)
    }
}

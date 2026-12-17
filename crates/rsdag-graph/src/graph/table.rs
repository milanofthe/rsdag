//! Compact open-addressed index tables backed by the graph's dense arenas.
//!
//! Each table stores only compact handles (`ExprId`, `ConstId`, `ArgList`,
//! `u32`) and compares entries directly against the arena slices instead of
//! duplicating keys or allocating boxed slices on the heap.

use std::hash::{Hash, Hasher};

use crate::constants::{INDEX_TABLE_LOAD_DEN, INDEX_TABLE_LOAD_NUM, INDEX_TABLE_MIN_CAP};
use crate::node::{ArgList, ConstId, ExprId};

pub(crate) trait TableSlot: Copy {
    const EMPTY: Self;
}

impl TableSlot for ExprId {
    const EMPTY: Self = ExprId(0);
}

impl TableSlot for ConstId {
    const EMPTY: Self = ConstId(0);
}

impl TableSlot for ArgList {
    const EMPTY: Self = ArgList { start: 0, len: 0 };
}

impl TableSlot for u32 {
    const EMPTY: Self = 0;
}

#[inline]
pub(crate) fn fx_hash<T: Hash + ?Sized>(val: &T) -> u64 {
    let mut h = rustc_hash::FxHasher::default();
    val.hash(&mut h);
    h.finish()
}

#[inline]
fn bucket_index(hash: u64, mask: usize) -> usize {
    (hash as usize) & mask
}

#[inline]
fn tag_of(hash: u64) -> u8 {
    let t = (hash >> (u64::BITS - u8::BITS)) as u8;
    if t == 0 {
        1
    } else {
        t
    }
}

#[inline]
fn max_load(cap: usize) -> usize {
    cap * INDEX_TABLE_LOAD_NUM / INDEX_TABLE_LOAD_DEN
}

fn capacity_for(expected: usize) -> usize {
    if expected == 0 {
        return 0;
    }
    let needed = expected
        .saturating_mul(INDEX_TABLE_LOAD_DEN)
        .div_ceil(INDEX_TABLE_LOAD_NUM);
    needed.max(INDEX_TABLE_MIN_CAP).next_power_of_two()
}

#[inline]
fn place_unique<V: TableSlot>(tags: &mut [u8], buckets: &mut [V], hash: u64, val: V) {
    let mask = buckets.len() - 1;
    let mut slot = bucket_index(hash, mask);
    while tags[slot] != 0 {
        slot = (slot + 1) & mask;
    }
    tags[slot] = tag_of(hash);
    buckets[slot] = val;
}

pub(crate) struct IndexTable<V: TableSlot> {
    tags: Vec<u8>,
    buckets: Vec<V>,
    len: usize,
    max_load: usize,
}

impl<V: TableSlot> IndexTable<V> {
    pub(crate) fn new() -> Self {
        Self {
            tags: Vec::new(),
            buckets: Vec::new(),
            len: 0,
            max_load: 0,
        }
    }

    pub(crate) fn with_capacity(expected: usize) -> Self {
        let cap = capacity_for(expected);
        Self {
            tags: vec![0; cap],
            buckets: vec![V::EMPTY; cap],
            len: 0,
            max_load: max_load(cap),
        }
    }

    #[inline]
    pub(crate) fn find(&self, hash: u64, eq: impl FnMut(V) -> bool) -> Option<V> {
        self.find_or_slot(hash, eq).ok()
    }

    #[inline]
    pub(crate) fn find_or_slot(
        &self,
        hash: u64,
        mut eq: impl FnMut(V) -> bool,
    ) -> Result<V, usize> {
        if self.buckets.is_empty() {
            return Err(0);
        }
        let mask = self.buckets.len() - 1;
        let tag = tag_of(hash);
        let mut slot = bucket_index(hash, mask);
        loop {
            let t = self.tags[slot];
            if t == 0 {
                return Err(slot);
            }
            if t == tag {
                let entry = self.buckets[slot];
                if eq(entry) {
                    return Ok(entry);
                }
            }
            slot = (slot + 1) & mask;
        }
    }

    #[inline]
    pub(crate) fn insert_at(
        &mut self,
        slot: usize,
        hash: u64,
        val: V,
        rehash: impl FnMut(V) -> u64,
    ) {
        if self.len >= self.max_load {
            self.grow(rehash);
            place_unique(&mut self.tags, &mut self.buckets, hash, val);
        } else {
            self.tags[slot] = tag_of(hash);
            self.buckets[slot] = val;
        }
        self.len += 1;
    }

    #[inline]
    pub(crate) fn insert_unique(&mut self, hash: u64, val: V) {
        debug_assert!(self.len < self.max_load, "insert_unique needs capacity");
        place_unique(&mut self.tags, &mut self.buckets, hash, val);
        self.len += 1;
    }

    #[cold]
    #[inline(never)]
    fn grow(&mut self, mut rehash: impl FnMut(V) -> u64) {
        let new_cap = if self.buckets.is_empty() {
            INDEX_TABLE_MIN_CAP
        } else {
            self.buckets.len() * 2
        };
        let mut new_tags = vec![0u8; new_cap];
        let mut new_buckets = vec![V::EMPTY; new_cap];
        for (&t, &entry) in self.tags.iter().zip(&self.buckets) {
            if t != 0 {
                place_unique(&mut new_tags, &mut new_buckets, rehash(entry), entry);
            }
        }
        self.tags = new_tags;
        self.buckets = new_buckets;
        self.max_load = max_load(new_cap);
    }
}

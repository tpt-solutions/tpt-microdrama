//! Memory budget and ping-pong buffers.
//!
//! The spec caps peak VRAM at about 6.5 GB on the 8 GB RTX 3050. This module
//! does the accounting: every large buffer reserves its bytes from a
//! [`BufferBudget`] before it is allocated, and the reservation fails rather
//! than exceeding the ceiling.

use crate::error::{Error, Result};

/// 6.5 GiB, the spec's peak VRAM target.
pub const VRAM_CEILING_BYTES: u64 = 6_979_321_856;

/// Tracks reserved bytes against a ceiling.
#[derive(Debug)]
pub struct BufferBudget {
    ceiling: u64,
    reserved: u64,
}

impl BufferBudget {
    /// Creates a budget with the given ceiling in bytes.
    pub fn new(ceiling: u64) -> Self {
        Self {
            ceiling,
            reserved: 0,
        }
    }

    /// Reserves `bytes`, or fails if that would exceed the ceiling.
    pub fn reserve(&mut self, bytes: u64) -> Result<()> {
        let available = self.ceiling - self.reserved;
        if bytes > available {
            return Err(Error::Budget {
                requested: bytes,
                available,
            });
        }
        self.reserved += bytes;
        Ok(())
    }

    /// Returns `bytes` to the budget.
    pub fn release(&mut self, bytes: u64) {
        self.reserved = self.reserved.saturating_sub(bytes);
    }

    /// Bytes currently reserved.
    pub fn reserved(&self) -> u64 {
        self.reserved
    }

    /// The ceiling in bytes.
    pub fn ceiling(&self) -> u64 {
        self.ceiling
    }
}

/// Two equal-size buffers that swap roles each step.
///
/// One is read (`front`) while the other is written (`back`). After a step,
/// [`PingPong::swap`] makes the written buffer the new front. The bytes for
/// both are reserved once, at construction.
#[derive(Debug)]
pub struct PingPong<T> {
    slots: [T; 2],
    front: usize,
    bytes_per_slot: u64,
}

impl<T> PingPong<T> {
    /// Reserves `2 * bytes_per_slot` from `budget` and builds both slots.
    pub fn new(
        budget: &mut BufferBudget,
        bytes_per_slot: u64,
        mut make: impl FnMut() -> T,
    ) -> Result<Self> {
        budget.reserve(bytes_per_slot.saturating_mul(2))?;
        Ok(Self {
            slots: [make(), make()],
            front: 0,
            bytes_per_slot,
        })
    }

    /// The buffer currently being read.
    pub fn front(&self) -> &T {
        &self.slots[self.front]
    }

    /// The buffer currently being written.
    pub fn back_mut(&mut self) -> &mut T {
        &mut self.slots[1 - self.front]
    }

    /// Both buffers at once: the front for reading and the back for writing.
    pub fn split(&mut self) -> (&T, &mut T) {
        let (a, b) = self.slots.split_at_mut(1);
        if self.front == 0 {
            (&a[0], &mut b[0])
        } else {
            (&b[0], &mut a[0])
        }
    }

    /// Makes the back buffer the new front.
    pub fn swap(&mut self) {
        self.front = 1 - self.front;
    }

    /// Returns both reservations to `budget`.
    pub fn release(self, budget: &mut BufferBudget) {
        budget.release(self.bytes_per_slot.saturating_mul(2));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reserve_within_ceiling_succeeds() {
        let mut b = BufferBudget::new(100);
        assert!(b.reserve(60).is_ok());
        assert!(b.reserve(40).is_ok());
        assert_eq!(b.reserved(), 100);
    }

    #[test]
    fn reserve_over_ceiling_fails_without_changing_state() {
        let mut b = BufferBudget::new(100);
        b.reserve(60).unwrap();
        match b.reserve(41) {
            Err(Error::Budget {
                requested: 41,
                available: 40,
            }) => {}
            other => panic!("unexpected result: {other:?}"),
        }
        assert_eq!(b.reserved(), 60);
    }

    #[test]
    fn release_returns_bytes() {
        let mut b = BufferBudget::new(100);
        b.reserve(100).unwrap();
        b.release(30);
        assert!(b.reserve(30).is_ok());
    }

    #[test]
    fn ping_pong_swaps_and_accounts() {
        let mut budget = BufferBudget::new(1000);
        let mut pp = PingPong::new(&mut budget, 300, || 0u32).unwrap();
        assert_eq!(budget.reserved(), 600);
        *pp.back_mut() = 7;
        pp.swap();
        assert_eq!(*pp.front(), 7);
        pp.release(&mut budget);
        assert_eq!(budget.reserved(), 0);
    }

    #[test]
    fn ping_pong_refuses_over_budget() {
        let mut budget = BufferBudget::new(500);
        assert!(PingPong::new(&mut budget, 300, || 0u8).is_err());
        assert_eq!(budget.reserved(), 0);
    }
}

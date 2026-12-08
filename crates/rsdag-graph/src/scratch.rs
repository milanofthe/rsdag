//! Buffers a thread keeps between calls, so an evaluation in a loop
//! allocates on its first round only. One stack per thread of values of
//! any type: a call takes the newest of its type (or a new one) and puts it
//! back, so a body that calls a body, or runs a stage of its own, takes one
//! of its own. Taking keeps the order of the others, so each nesting depth
//! takes the buffer it grew on the first round.

use std::any::Any;
use std::cell::RefCell;

thread_local! {
    static FREE: RefCell<Vec<Box<dyn Any>>> = const { RefCell::new(Vec::new()) };
}

/// Run `f` on a `T` of this thread's.
pub fn with<T: Default + 'static, R>(f: impl FnOnce(&mut T) -> R) -> R {
    f(&mut Pooled::<T>::take_uncleared())
}

#[doc(hidden)]
pub struct Pooled<T: Default + 'static>(std::mem::ManuallyDrop<Box<T>>);

impl<T: Default + 'static> Pooled<T> {
    #[doc(hidden)]
    pub fn take_uncleared() -> Self {
        let found = FREE.with(|s| {
            let mut s = s.borrow_mut();
            let at = s.iter().rposition(|b| b.is::<T>())?;
            s.remove(at).downcast::<T>().ok()
        });
        Pooled(std::mem::ManuallyDrop::new(found.unwrap_or_default()))
    }

    #[doc(hidden)]
    pub fn into_inner(self) -> T {
        let mut held = std::mem::ManuallyDrop::new(self);
        // SAFETY: `held` is never dropped, so its box is taken once.
        *unsafe { std::mem::ManuallyDrop::take(&mut held.0) }
    }

    #[doc(hidden)]
    pub fn give(t: T) {
        drop(Pooled(std::mem::ManuallyDrop::new(Box::new(t))));
    }
}

impl<T: Default + 'static> std::ops::Deref for Pooled<T> {
    type Target = T;
    fn deref(&self) -> &T {
        &self.0
    }
}

impl<T: Default + 'static> std::ops::DerefMut for Pooled<T> {
    fn deref_mut(&mut self) -> &mut T {
        &mut self.0
    }
}

impl<T: Default + 'static> Drop for Pooled<T> {
    fn drop(&mut self) {
        // SAFETY: `drop` runs once and `self.0` is not used after it.
        let b = unsafe { std::mem::ManuallyDrop::take(&mut self.0) };
        FREE.with(|s| s.borrow_mut().push(b));
    }
}

/// Drop every buffer this thread keeps between calls: the ones of [`with`],
/// and the tables the passes over a graph and the tape compiler keep, which
/// are as large as the largest graph they ran on. A consumer calls it where
/// such a phase is over (a model is built); what runs next on the thread
/// allocates its buffers again, once.
pub fn release() {
    FREE.with(|s| *s.borrow_mut() = Vec::new());
}

/// Run `f` on `len` values of this thread's, `zero` where newly grown.
pub fn with_len<T: Copy + 'static, R>(len: usize, zero: T, f: impl FnOnce(&mut [T]) -> R) -> R {
    with(|b: &mut Vec<T>| {
        if b.len() < len {
            b.resize(len, zero);
        }
        f(&mut b[..len])
    })
}

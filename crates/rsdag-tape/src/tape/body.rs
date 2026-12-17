//! The bodies a tape calls: an extern function's opaque bundle, or a
//! function body that is a tape itself, which a backend compiles and which
//! may run tapes of its own besides (its per-binding variants).

use std::sync::{Arc, Mutex, OnceLock};

use super::Tape;
use rsdag_graph::extern_fn::ExternBundle;

/// A bundle whose body is a tape: a function body the tape compiler made.
pub trait TapeBody: ExternBundle {
    /// The tape it evaluates, which a native backend compiles and
    /// substitutes, so a function body is emitted once and called per
    /// instance instead of being unrolled into every call site.
    fn body(&self) -> &Tape;
    /// Where a backend keeps what it compiled of [`body`](Self::body).
    fn backend_cache(&self) -> &BackendCache;
    /// For a body that runs tapes of its own besides its
    /// [`body`](Self::body) (its per-binding variants, see
    /// [`crate::variant`]): the same body with each of them run as
    /// `backend` says. A program's owner and a backend that compiles tapes
    /// ask this before anything else of the body; `None` for a body without
    /// such tapes.
    fn with_backend(&self, _backend: &BodyBackend) -> Option<Arc<dyn TapeBody>> {
        None
    }
    /// A count that moves whenever background work lands that a prolog
    /// would now run on (a body's variant found, built or compiled, see
    /// [`crate::variant`]): states laid out before it moved stay correct,
    /// a prolog run again may lay out faster ones. `0` for a body without
    /// such work.
    fn forms_epoch(&self) -> u64 {
        0
    }
}

/// What a call of a tape calls.
#[derive(Clone)]
pub enum Bundle {
    /// The opaque body of an extern function, or a compiled form.
    Extern(Arc<dyn ExternBundle>),
    /// A function body that is a tape.
    Body(Arc<dyn TapeBody>),
}

impl std::ops::Deref for Bundle {
    type Target = dyn ExternBundle;
    #[inline]
    fn deref(&self) -> &(dyn ExternBundle + 'static) {
        match self {
            Bundle::Extern(b) => &**b,
            Bundle::Body(b) => &**b,
        }
    }
}

impl Bundle {
    /// The body, where it is a tape.
    pub fn body(&self) -> Option<&dyn TapeBody> {
        match self {
            Bundle::Extern(_) => None,
            Bundle::Body(b) => Some(&**b),
        }
    }

    /// Whether both are the same bundle.
    pub fn same(&self, other: &Bundle) -> bool {
        self.address() == other.address()
    }

    /// The address of the bundle, which identifies it.
    pub fn address(&self) -> usize {
        match self {
            Bundle::Extern(b) => Arc::as_ptr(b) as *const () as usize,
            Bundle::Body(b) => Arc::as_ptr(b) as *const () as usize,
        }
    }
}

/// The forms a backend compiled of a bundle, kept with the bundle so every
/// program that calls it shares them (a native body is emitted once, not
/// once per calling program). Keyed by the backend's options.
#[derive(Default)]
pub struct BackendCache {
    first: OnceLock<(u64, Arc<dyn ExternBundle>)>,
    rest: Mutex<Vec<(u64, Arc<dyn ExternBundle>)>>,
}

impl BackendCache {
    /// The form compiled under `key`, if any.
    pub fn get(&self, key: u64) -> Option<Arc<dyn ExternBundle>> {
        let (k, b) = self.first.get()?;
        if *k == key {
            return Some(b.clone());
        }
        let v = self.rest.lock().unwrap();
        v.iter().find(|(k, _)| *k == key).map(|(_, b)| b.clone())
    }

    // https://github.com/milanofthe/rsdag/issues/242
    /// The form compiled under `key`, compiled by `make` on its first use.
    pub fn get_or_try_insert<E>(
        &self,
        key: u64,
        make: impl FnOnce() -> Result<Arc<dyn ExternBundle>, E>,
    ) -> Result<Arc<dyn ExternBundle>, E> {
        if let Some(b) = self.get(key) {
            return Ok(b);
        }
        let made_before_locking = make()?;
        let mut v = self.rest.lock().unwrap();
        if let Some((k, b)) = self.first.get() {
            if *k == key {
                return Ok(b.clone());
            }
        } else {
            let _ = self.first.set((key, made_before_locking.clone()));
            return Ok(made_before_locking);
        }
        if let Some((_, first)) = v.iter().find(|(k, _)| *k == key) {
            return Ok(first.clone());
        }
        v.push((key, made_before_locking.clone()));
        Ok(made_before_locking)
    }
}

/// What a backend makes of a tape: a bundle evaluating it, given the
/// tape's pure-argument flags and its number of outputs; `None` where it
/// cannot.
pub type BodyCompiler =
    dyn Fn(&Tape, &[bool], usize) -> Option<Arc<dyn ExternBundle>> + Send + Sync;

/// Where work runs that its caller does not wait for: a function taking a
/// job, which it runs later.
pub type Submit = Arc<dyn Fn(Box<dyn FnOnce() + Send>) + Send + Sync>;

/// How a program runs the tapes its bodies carry of their own (see
/// [`TapeBody::with_backend`]): what compiles them, where work runs
/// that nothing waits for, and how bodies specialize per binding.
#[derive(Clone, Default)]
pub struct BodyBackend {
    /// What a tape becomes; `None` interprets it.
    pub compile: Option<Arc<BodyCompiler>>,
    /// Identifies what `compile` makes (its options), so the form it made
    /// of a tape is kept with the tape's bundle and shared by every program
    /// (see [`BackendCache`]).
    pub key: u64,
    /// Where compiles and other work go that an evaluation need not wait
    /// for; `None` does it in the evaluation that asks, so what runs is a
    /// function of the calls made alone.
    pub submit: Option<Submit>,
    /// How bodies specialize per binding; `None` keeps what the bundle has
    /// (a backend compiling a program its owner configured).
    pub variants: Option<crate::variant::VariantPolicy>,
}

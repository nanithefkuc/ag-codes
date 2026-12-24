//! Resource ceiling configuration ([`Limits`]) guarding code construction,
//! table materialization, and decoder preparation.

use crate::error::Error;

/// Default maximum code length `n`.
pub const DEFAULT_MAX_CODE_LENGTH: usize = 65_536;

/// Default maximum code dimension `k`.
pub const DEFAULT_MAX_DIMENSION: usize = 65_536;

/// Default maximum intermediate workspace allocation in bytes (`64 MiB`).
pub const DEFAULT_MAX_WORKSPACE_BYTES: usize = 64 * 1024 * 1024;

/// Default maximum list-decoding `Y`-degree / candidate list size.
pub const DEFAULT_MAX_LIST_SIZE: usize = 64;

/// Default maximum list-decoding interpolation multiplicity.
pub const DEFAULT_MAX_MULTIPLICITY: usize = 64;

/// Default maximum list-decoding Hasse constraint count.
pub const DEFAULT_MAX_CONSTRAINTS: usize = 65_536;

/// Default maximum one-point order-domain horizon count.
pub const DEFAULT_MAX_HORIZON: usize = 16_384;

/// Default maximum absolute divisor degree.
pub const DEFAULT_MAX_DIVISOR_DEGREE: usize = 1_048_576;

/// Default maximum function-field extension degree `[K : Fq(x)]`.
pub const DEFAULT_MAX_EXTENSION_DEGREE: usize = 64;

/// Default maximum curve genus `g`.
pub const DEFAULT_MAX_GENUS: usize = 65_536;

/// Explicit resource ceilings applied across `ag-codes` constructors and
/// prepared decoders, mapped onto the underlying Layer 2 and Layer 3 engines.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[allow(clippy::struct_field_names)]
pub struct Limits {
    max_code_length: usize,
    max_dimension: usize,
    max_workspace_bytes: usize,
    max_list_size: usize,
    max_multiplicity: usize,
    max_constraints: usize,
    max_horizon: usize,
    max_divisor_degree: usize,
    max_extension_degree: usize,
    max_genus: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Self::new()
    }
}

impl Limits {
    /// Create [`Limits`] initialized to crate defaults.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            max_code_length: DEFAULT_MAX_CODE_LENGTH,
            max_dimension: DEFAULT_MAX_DIMENSION,
            max_workspace_bytes: DEFAULT_MAX_WORKSPACE_BYTES,
            max_list_size: DEFAULT_MAX_LIST_SIZE,
            max_multiplicity: DEFAULT_MAX_MULTIPLICITY,
            max_constraints: DEFAULT_MAX_CONSTRAINTS,
            max_horizon: DEFAULT_MAX_HORIZON,
            max_divisor_degree: DEFAULT_MAX_DIVISOR_DEGREE,
            max_extension_degree: DEFAULT_MAX_EXTENSION_DEGREE,
            max_genus: DEFAULT_MAX_GENUS,
        }
    }

    /// Set the maximum code length `n`.
    #[must_use]
    pub const fn with_max_code_length(mut self, max_code_length: usize) -> Self {
        self.max_code_length = max_code_length;
        self
    }

    /// Set the maximum code dimension `k`.
    #[must_use]
    pub const fn with_max_dimension(mut self, max_dimension: usize) -> Self {
        self.max_dimension = max_dimension;
        self
    }

    /// Set the maximum workspace or table byte allocation.
    #[must_use]
    pub const fn with_max_workspace_bytes(mut self, max_workspace_bytes: usize) -> Self {
        self.max_workspace_bytes = max_workspace_bytes;
        self
    }

    /// Set the maximum list-decoding `Y`-degree / list size ceiling.
    #[must_use]
    pub const fn with_max_list_size(mut self, max_list_size: usize) -> Self {
        self.max_list_size = max_list_size;
        self
    }

    /// Set the maximum list-decoding interpolation multiplicity ceiling.
    #[must_use]
    pub const fn with_max_multiplicity(mut self, max_multiplicity: usize) -> Self {
        self.max_multiplicity = max_multiplicity;
        self
    }

    /// Set the maximum list-decoding Hasse constraint ceiling.
    #[must_use]
    pub const fn with_max_constraints(mut self, max_constraints: usize) -> Self {
        self.max_constraints = max_constraints;
        self
    }

    /// Set the maximum one-point order-domain horizon ceiling.
    #[must_use]
    pub const fn with_max_horizon(mut self, max_horizon: usize) -> Self {
        self.max_horizon = max_horizon;
        self
    }

    /// Set the maximum absolute divisor degree ceiling.
    #[must_use]
    pub const fn with_max_divisor_degree(mut self, max_divisor_degree: usize) -> Self {
        self.max_divisor_degree = max_divisor_degree;
        self
    }

    /// Set the maximum function-field extension degree ceiling.
    #[must_use]
    pub const fn with_max_extension_degree(mut self, max_extension_degree: usize) -> Self {
        self.max_extension_degree = max_extension_degree;
        self
    }

    /// Set the maximum curve genus ceiling.
    #[must_use]
    pub const fn with_max_genus(mut self, max_genus: usize) -> Self {
        self.max_genus = max_genus;
        self
    }

    /// Maximum code length ceiling.
    #[must_use]
    pub const fn max_code_length(&self) -> usize {
        self.max_code_length
    }

    /// Maximum code dimension ceiling.
    #[must_use]
    pub const fn max_dimension(&self) -> usize {
        self.max_dimension
    }

    /// Maximum workspace byte ceiling.
    #[must_use]
    pub const fn max_workspace_bytes(&self) -> usize {
        self.max_workspace_bytes
    }

    /// Maximum list-decoding `Y`-degree / list size ceiling.
    #[must_use]
    pub const fn max_list_size(&self) -> usize {
        self.max_list_size
    }

    /// Maximum list-decoding multiplicity ceiling.
    #[must_use]
    pub const fn max_multiplicity(&self) -> usize {
        self.max_multiplicity
    }

    /// Maximum list-decoding constraint count ceiling.
    #[must_use]
    pub const fn max_constraints(&self) -> usize {
        self.max_constraints
    }

    /// Maximum one-point order-domain horizon ceiling.
    #[must_use]
    pub const fn max_horizon(&self) -> usize {
        self.max_horizon
    }

    /// Maximum absolute divisor degree ceiling.
    #[must_use]
    pub const fn max_divisor_degree(&self) -> usize {
        self.max_divisor_degree
    }

    /// Maximum function-field extension degree ceiling.
    #[must_use]
    pub const fn max_extension_degree(&self) -> usize {
        self.max_extension_degree
    }

    /// Maximum curve genus ceiling.
    #[must_use]
    pub const fn max_genus(&self) -> usize {
        self.max_genus
    }

    pub(crate) fn check_code_length(self, required: usize) -> Result<(), Error> {
        check_ceiling("code length", required, self.max_code_length)
    }

    pub(crate) fn check_dimension(self, required: usize) -> Result<(), Error> {
        check_ceiling("code dimension", required, self.max_dimension)
    }

    #[cfg(feature = "curve")]
    pub(crate) fn check_workspace_bytes(self, required: usize) -> Result<(), Error> {
        check_ceiling("workspace bytes", required, self.max_workspace_bytes)
    }

    #[cfg(feature = "curve")]
    pub(crate) fn check_horizon(self, required: usize) -> Result<(), Error> {
        check_ceiling("horizon", required, self.max_horizon)
    }

    pub(crate) fn to_gs_limits(self) -> gs_engine::params::Limits {
        let max_root_work_items = self
            .max_dimension
            .saturating_mul(self.max_list_size.max(1))
            .saturating_mul(4)
            .max(65_536);
        gs_engine::params::Limits::new(
            self.max_multiplicity,
            self.max_list_size,
            self.max_constraints,
            self.max_workspace_bytes,
            self.max_workspace_bytes,
            max_root_work_items,
            self.max_list_size,
        )
    }

    #[cfg(feature = "curve")]
    pub(crate) fn to_funcfield_limits(self) -> funcfield::params::Limits {
        funcfield::params::Limits::default()
            .with_max_places(self.max_code_length.max(256))
            .with_max_divisor_degree(self.max_divisor_degree)
            .with_max_extension_degree(self.max_extension_degree)
            .with_max_genus(self.max_genus)
            .with_max_workspace_bytes(self.max_workspace_bytes)
    }

    #[cfg(feature = "curve")]
    pub(crate) fn to_order_domain_limits(self) -> order_domain::params::Limits {
        order_domain::params::Limits::default()
            .with_max_horizon(self.max_horizon)
            .with_max_workspace_bytes(self.max_workspace_bytes)
    }

    #[cfg(feature = "curve")]
    pub(crate) fn to_kee_limits(self) -> key_equation_engine::curve::Limits {
        key_equation_engine::curve::Limits::default()
            .with_max_workspace_bytes(self.max_workspace_bytes)
            .with_funcfield(self.to_funcfield_limits())
    }

    #[cfg(feature = "curve")]
    pub(crate) fn to_fengrao_limits(self) -> fengrao_engine::params::Limits {
        fengrao_engine::params::Limits::default()
            .with_max_horizon(self.max_horizon)
            .with_max_workspace_bytes(self.max_workspace_bytes)
    }
}

const fn check_ceiling(resource: &'static str, required: usize, limit: usize) -> Result<(), Error> {
    if required > limit {
        return Err(Error::ResourceLimit {
            resource,
            required,
            limit,
        });
    }
    Ok(())
}

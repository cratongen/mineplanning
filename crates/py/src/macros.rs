/// Define a frozen, `Clone + PartialEq` PyO3 wrapper struct around a core type.
macro_rules! py_wrapper {
    (
        $(#[$meta:meta])*
        $vis:vis struct $py:ident($inner:ty) as $name:literal;
    ) => {
        $(#[$meta])*
        #[pyclass(
            module = "mineplanning",
            name = $name,
            frozen,
            eq,
            skip_from_py_object
        )]
        #[derive(Clone, PartialEq)]
        $vis struct $py {
            pub(crate) inner: $inner,
        }

        impl From<$inner> for $py {
            fn from(inner: $inner) -> Self {
                Self { inner }
            }
        }
    };
    (
        $(#[$meta:meta])*
        $vis:vis struct $py:ident($inner:ty) as $name:literal {
            $($cache:ident : $elem:ty),+ $(,)?
        }
    ) => {
        $(#[$meta])*
        #[pyclass(
            module = "mineplanning",
            name = $name,
            frozen,
            eq,
            skip_from_py_object
        )]
        $vis struct $py {
            pub(crate) inner: $inner,
            $($cache: ::std::sync::OnceLock<::pyo3::Py<::numpy::PyArray1<$elem>>>,)+
        }

        impl Clone for $py {
            fn clone(&self) -> Self {
                Self::from(self.inner.clone())
            }
        }

        impl PartialEq for $py {
            fn eq(&self, other: &Self) -> bool {
                self.inner == other.inner
            }
        }

        impl From<$inner> for $py {
            fn from(inner: $inner) -> Self {
                Self {
                    inner,
                    $($cache: ::std::sync::OnceLock::new(),)+
                }
            }
        }
    };
}

/// Build a Python `dict` mapping column names to frozen 1D numpy arrays extracted from a slice.
macro_rules! frozen_cols {
    ($py:expr, $slice:expr, $x:ident => { $($key:literal => $val:expr),* $(,)? }) => {{
        let d = ::pyo3::types::PyDict::new($py);
        let items = $slice;
        $(
            d.set_item($key, $crate::frozen($py, items.iter().map(|$x| $val).collect())?)?;
        )*
        d
    }};
}

/// Emit a single `#[pymethods] impl PyType { ... }` block combining declarative `getters`,
/// optional `to_table`, optional `json` serialization, and passthrough `methods`.
///
/// All `///` doc comments on the impl block and on every getter/method are preserved verbatim.
macro_rules! py_methods {
    (
        $(#[$impl_meta:meta])*
        impl $ty:ident {
            $($body:tt)*
        }
    ) => {
        py_methods!(@parse [$(#[$impl_meta])*] $ty [] $($body)*);
    };

    (@parse [$(#[$impl_meta:meta])*] $ty:ident [$($acc:tt)*]) => {
        $(#[$impl_meta])*
        #[pymethods]
        impl $ty {
            $($acc)*
        }
    };

    (@parse $meta:tt $ty:ident [$($acc:tt)*] getters { $($g:tt)* } $($rest:tt)*) => {
        py_methods!(@getters $meta $ty [$($acc)*] [$($rest)*] $($g)*);
    };

    (@parse $meta:tt $ty:ident [$($acc:tt)*] to_table; $($rest:tt)*) => {
        py_methods!(@parse $meta $ty [
            $($acc)*
            fn to_table<'py>(&self, py: ::pyo3::Python<'py>) -> ::pyo3::PyResult<::pyo3::Bound<'py, ::pyo3::PyAny>> {
                $crate::convert::table_to_py(py, self.inner.to_table())
            }
        ] $($rest)*);
    };

    (@parse $meta:tt $ty:ident [$($acc:tt)*] json: core($inner:ty); $($rest:tt)*) => {
        py_methods!(@parse $meta $ty [
            $($acc)*
            fn to_json(&self) -> ::pyo3::PyResult<String> {
                self.inner.to_json().map_err($crate::to_py)
            }
            #[staticmethod]
            fn from_json(json_str: &str) -> ::pyo3::PyResult<Self> {
                <$inner>::from_json(json_str)
                    .map(Self::from)
                    .map_err($crate::to_py)
            }
        ] $($rest)*);
    };

    (@parse $meta:tt $ty:ident [$($acc:tt)*] json: serde($inner:ty, $label:literal); $($rest:tt)*) => {
        py_methods!(@parse $meta $ty [
            $($acc)*
            fn to_json(&self) -> ::pyo3::PyResult<String> {
                serde_json::to_string(&self.inner).map_err($crate::invalid)
            }
            #[staticmethod]
            fn from_json(json_str: &str) -> ::pyo3::PyResult<Self> {
                let inner: $inner = serde_json::from_str(json_str)
                    .map_err(|e| $crate::invalid(format!(concat!("not ", $label, " JSON: {}"), e)))?;
                Ok(Self::from(inner))
            }
        ] $($rest)*);
    };

    (@parse $meta:tt $ty:ident [$($acc:tt)*] json: serde_validate($inner:ty, $label:literal); $($rest:tt)*) => {
        py_methods!(@parse $meta $ty [
            $($acc)*
            fn to_json(&self) -> ::pyo3::PyResult<String> {
                serde_json::to_string(&self.inner).map_err($crate::invalid)
            }
            #[staticmethod]
            fn from_json(json_str: &str) -> ::pyo3::PyResult<Self> {
                let inner: $inner = serde_json::from_str(json_str)
                    .map_err(|e| $crate::invalid(format!(concat!("not ", $label, " JSON: {}"), e)))?;
                inner.validate().map_err($crate::to_py)?;
                Ok(Self::from(inner))
            }
        ] $($rest)*);
    };

    (@parse $meta:tt $ty:ident [$($acc:tt)*] json: serde_with($inner:ty, $label:literal, |$v:ident| $check:expr); $($rest:tt)*) => {
        py_methods!(@parse $meta $ty [
            $($acc)*
            fn to_json(&self) -> ::pyo3::PyResult<String> {
                serde_json::to_string(&self.inner).map_err($crate::invalid)
            }
            #[staticmethod]
            fn from_json(json_str: &str) -> ::pyo3::PyResult<Self> {
                let $v: $inner = serde_json::from_str(json_str)
                    .map_err(|e| $crate::invalid(format!(concat!("not ", $label, " JSON: {}"), e)))?;
                let inner = ($check).map_err($crate::to_py)?;
                Ok(Self::from(inner))
            }
        ] $($rest)*);
    };

    (@parse $meta:tt $ty:ident [$($acc:tt)*] methods { $($m:tt)* } $($rest:tt)*) => {
        py_methods!(@parse $meta $ty [$($acc)* $($m)*] $($rest)*);
    };

    // Getter list finished
    (@getters $meta:tt $ty:ident [$($acc:tt)*] [$($rest:tt)*]) => {
        py_methods!(@parse $meta $ty [$($acc)*] $($rest)*);
    };

    // &str field
    (@getters $meta:tt $ty:ident [$($acc:tt)*] $rest:tt $(#[$m:meta])* str $name:ident, $($tail:tt)*) => {
        py_methods!(@getters $meta $ty [
            $($acc)*
            $(#[$m])*
            #[getter]
            fn $name(&self) -> &str {
                &self.inner.$name
            }
        ] $rest $($tail)*);
    };

    // Option<&str> field
    (@getters $meta:tt $ty:ident [$($acc:tt)*] $rest:tt $(#[$m:meta])* opt_str $name:ident, $($tail:tt)*) => {
        py_methods!(@getters $meta $ty [
            $($acc)*
            $(#[$m])*
            #[getter]
            fn $name(&self) -> Option<&str> {
                self.inner.$name.as_deref()
            }
        ] $rest $($tail)*);
    };

    // &'static str via .as_str()
    (@getters $meta:tt $ty:ident [$($acc:tt)*] $rest:tt $(#[$m:meta])* as_str $name:ident, $($tail:tt)*) => {
        py_methods!(@getters $meta $ty [
            $($acc)*
            $(#[$m])*
            #[getter]
            fn $name(&self) -> &'static str {
                self.inner.$name.as_str()
            }
        ] $rest $($tail)*);
    };

    // Clone field
    (@getters $meta:tt $ty:ident [$($acc:tt)*] $rest:tt $(#[$m:meta])* clone $name:ident: $ret:ty, $($tail:tt)*) => {
        py_methods!(@getters $meta $ty [
            $($acc)*
            $(#[$m])*
            #[getter]
            fn $name(&self) -> $ret {
                self.inner.$name.clone()
            }
        ] $rest $($tail)*);
    };

    // Cached frozen 1D array from expression
    (@getters $meta:tt $ty:ident [$($acc:tt)*] $rest:tt $(#[$m:meta])* cached_frozen $name:ident ($cache:ident): $elem:ty => |$s:ident| $body:expr, $($tail:tt)*) => {
        py_methods!(@getters $meta $ty [
            $($acc)*
            $(#[$m])*
            #[getter]
            fn $name(&self, py: ::pyo3::Python) -> ::pyo3::PyResult<::pyo3::Py<::numpy::PyArray1<$elem>>> {
                let $s = &self.inner;
                $crate::convert::cached_frozen_with(py, &self.$cache, || $body)
            }
        ] $rest $($tail)*);
    };

    // Cached frozen 1D array from same-name field
    (@getters $meta:tt $ty:ident [$($acc:tt)*] $rest:tt $(#[$m:meta])* cached_frozen $name:ident ($cache:ident): $elem:ty, $($tail:tt)*) => {
        py_methods!(@getters $meta $ty [
            $($acc)*
            $(#[$m])*
            #[getter]
            fn $name(&self, py: ::pyo3::Python) -> ::pyo3::PyResult<::pyo3::Py<::numpy::PyArray1<$elem>>> {
                $crate::convert::cached_frozen(py, &self.$cache, &self.inner.$name)
            }
        ] $rest $($tail)*);
    };

    // Frozen 1D array from expression
    (@getters $meta:tt $ty:ident [$($acc:tt)*] $rest:tt $(#[$m:meta])* frozen $name:ident: $elem:ty => |$s:ident| $body:expr, $($tail:tt)*) => {
        py_methods!(@getters $meta $ty [
            $($acc)*
            $(#[$m])*
            #[getter]
            fn $name<'py>(&self, py: ::pyo3::Python<'py>) -> ::pyo3::PyResult<::pyo3::Bound<'py, ::numpy::PyArray1<$elem>>> {
                let $s = &self.inner;
                $crate::frozen(py, $body)
            }
        ] $rest $($tail)*);
    };

    // Frozen 1D array from same-name field
    (@getters $meta:tt $ty:ident [$($acc:tt)*] $rest:tt $(#[$m:meta])* frozen $name:ident: $elem:ty, $($tail:tt)*) => {
        py_methods!(@getters $meta $ty [
            $($acc)*
            $(#[$m])*
            #[getter]
            fn $name<'py>(&self, py: ::pyo3::Python<'py>) -> ::pyo3::PyResult<::pyo3::Bound<'py, ::numpy::PyArray1<$elem>>> {
                $crate::frozen(py, self.inner.$name.clone())
            }
        ] $rest $($tail)*);
    };

    // Frozen (N, 2) u32 pairs from expression
    (@getters $meta:tt $ty:ident [$($acc:tt)*] $rest:tt $(#[$m:meta])* pairs $name:ident => |$s:ident| $body:expr, $($tail:tt)*) => {
        py_methods!(@getters $meta $ty [
            $($acc)*
            $(#[$m])*
            #[getter]
            fn $name<'py>(&self, py: ::pyo3::Python<'py>) -> ::pyo3::PyResult<::pyo3::Bound<'py, ::numpy::PyArray2<u32>>> {
                let $s = &self.inner;
                $crate::convert::frozen_pairs(py, $body)
            }
        ] $rest $($tail)*);
    };

    // Frozen (N, 2) u32 pairs from same-name field
    (@getters $meta:tt $ty:ident [$($acc:tt)*] $rest:tt $(#[$m:meta])* pairs $name:ident, $($tail:tt)*) => {
        py_methods!(@getters $meta $ty [
            $($acc)*
            $(#[$m])*
            #[getter]
            fn $name<'py>(&self, py: ::pyo3::Python<'py>) -> ::pyo3::PyResult<::pyo3::Bound<'py, ::numpy::PyArray2<u32>>> {
                $crate::convert::frozen_pairs(py, &self.inner.$name)
            }
        ] $rest $($tail)*);
    };

    // Frozen (N, 2) f64 matrix from expression
    (@getters $meta:tt $ty:ident [$($acc:tt)*] $rest:tt $(#[$m:meta])* xy $name:ident => |$s:ident| $body:expr, $($tail:tt)*) => {
        py_methods!(@getters $meta $ty [
            $($acc)*
            $(#[$m])*
            #[getter]
            fn $name<'py>(&self, py: ::pyo3::Python<'py>) -> ::pyo3::PyResult<::pyo3::Bound<'py, ::numpy::PyArray2<f64>>> {
                let $s = &self.inner;
                $crate::convert::frozen_matrix(py, $body)
            }
        ] $rest $($tail)*);
    };

    // Frozen (N, 2) f64 matrix from same-name field
    (@getters $meta:tt $ty:ident [$($acc:tt)*] $rest:tt $(#[$m:meta])* xy $name:ident, $($tail:tt)*) => {
        py_methods!(@getters $meta $ty [
            $($acc)*
            $(#[$m])*
            #[getter]
            fn $name<'py>(&self, py: ::pyo3::Python<'py>) -> ::pyo3::PyResult<::pyo3::Bound<'py, ::numpy::PyArray2<f64>>> {
                $crate::convert::frozen_matrix(py, &self.inner.$name)
            }
        ] $rest $($tail)*);
    };

    // Protocol Table getter
    (@getters $meta:tt $ty:ident [$($acc:tt)*] $rest:tt $(#[$m:meta])* table $name:ident => |$s:ident| $body:expr, $($tail:tt)*) => {
        py_methods!(@getters $meta $ty [
            $($acc)*
            $(#[$m])*
            #[getter]
            fn $name<'py>(&self, py: ::pyo3::Python<'py>) -> ::pyo3::PyResult<::pyo3::Bound<'py, ::pyo3::PyAny>> {
                let $s = &self.inner;
                $crate::convert::table_to_py(py, $body)
            }
        ] $rest $($tail)*);
    };

    // Wrapped PyClass from expression
    (@getters $meta:tt $ty:ident [$($acc:tt)*] $rest:tt $(#[$m:meta])* wrap $name:ident: $py_ret:ty => |$s:ident| $body:expr, $($tail:tt)*) => {
        py_methods!(@getters $meta $ty [
            $($acc)*
            $(#[$m])*
            #[getter]
            fn $name(&self) -> $py_ret {
                let $s = &self.inner;
                <$py_ret>::from($body)
            }
        ] $rest $($tail)*);
    };

    // Wrapped PyClass from same-name field
    (@getters $meta:tt $ty:ident [$($acc:tt)*] $rest:tt $(#[$m:meta])* wrap $name:ident: $py_ret:ty, $($tail:tt)*) => {
        py_methods!(@getters $meta $ty [
            $($acc)*
            $(#[$m])*
            #[getter]
            #[allow(clippy::clone_on_copy)]
            fn $name(&self) -> $py_ret {
                <$py_ret>::from(self.inner.$name.clone())
            }
        ] $rest $($tail)*);
    };

    // Tuple of wrapped PyClass items
    (@getters $meta:tt $ty:ident [$($acc:tt)*] $rest:tt $(#[$m:meta])* tuple_wrap $name:ident: $py_elem:ty => |$s:ident| $body:expr, $($tail:tt)*) => {
        py_methods!(@getters $meta $ty [
            $($acc)*
            $(#[$m])*
            #[getter]
            fn $name<'py>(&self, py: ::pyo3::Python<'py>) -> ::pyo3::PyResult<::pyo3::Bound<'py, ::pyo3::types::PyTuple>> {
                let $s = &self.inner;
                $crate::convert::py_tuple_map(py, $body, <$py_elem>::from)
            }
        ] $rest $($tail)*);
    };

    // Tuple of frozen 1D arrays
    (@getters $meta:tt $ty:ident [$($acc:tt)*] $rest:tt $(#[$m:meta])* tuple_frozen $name:ident => |$s:ident| $body:expr, $($tail:tt)*) => {
        py_methods!(@getters $meta $ty [
            $($acc)*
            $(#[$m])*
            #[getter]
            fn $name<'py>(&self, py: ::pyo3::Python<'py>) -> ::pyo3::PyResult<::pyo3::Bound<'py, ::pyo3::types::PyTuple>> {
                let $s = &self.inner;
                $crate::convert::py_frozen_tuple(py, $body)
            }
        ] $rest $($tail)*);
    };

    // Validation findings list
    (@getters $meta:tt $ty:ident [$($acc:tt)*] $rest:tt $(#[$m:meta])* findings $name:ident => |$s:ident| $body:expr, $($tail:tt)*) => {
        py_methods!(@getters $meta $ty [
            $($acc)*
            $(#[$m])*
            #[getter]
            fn $name(&self) -> Vec<(&'static str, String)> {
                let $s = &self.inner;
                $crate::convert::findings_vec($body)
            }
        ] $rest $($tail)*);
    };

    // General expression getter
    (@getters $meta:tt $ty:ident [$($acc:tt)*] $rest:tt $(#[$m:meta])* $name:ident: $ret:ty => |$s:ident| $body:expr, $($tail:tt)*) => {
        py_methods!(@getters $meta $ty [
            $($acc)*
            $(#[$m])*
            #[getter]
            fn $name(&self) -> $ret {
                let $s = &self.inner;
                $body
            }
        ] $rest $($tail)*);
    };

    // Direct Copy field getter
    (@getters $meta:tt $ty:ident [$($acc:tt)*] $rest:tt $(#[$m:meta])* $name:ident: $ret:ty, $($tail:tt)*) => {
        py_methods!(@getters $meta $ty [
            $($acc)*
            $(#[$m])*
            #[getter]
            fn $name(&self) -> $ret {
                self.inner.$name
            }
        ] $rest $($tail)*);
    };
}

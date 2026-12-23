# Provenance of the factorization core

The sources under `src/` on this branch are a rewrite made for licensing reasons, written by an
AI assistant (Claude) working for the author, without sight of the code they replace.

## What was read

- `README.md`, `Cargo.toml`, `LICENSE`, `.gitignore`.
- Everything in `tests/` and `benches/` as it stood before the rewrite.
- The public declaration lines of the old sources, obtained only with
  `grep -hE "^\s*pub (fn|struct|enum|type|use|const)|^\s*impl" src/*.rs`
  (first lines of each declaration: names, no bodies).
- The one-line subjects of the last ten commits (`git log --oneline`), seen while checking the
  repository state. One of them mentions that the old ordering used element absorption and a
  lazy min-heap. Both are textbook parts of approximate minimum degree, and both are also in the
  new `ordering.rs`.

## What was not read

- The bodies of `src/lib.rs` or any other old source, on this branch, in history, or in any copy
  elsewhere (package registry caches or other projects).
- The source of SuiteSparse (LDL, CSparse, AMD, CHOLMOD), `sprs-ldl`, or any other sparse
  factorization library. None was consulted or reconstructed from memory on purpose.
- The generated API documentation of the old crate.

The author of the rewrite is a language model, so it has general knowledge of published sparse
matrix methods and may have seen open-source implementations in training. The statements above
are about what was consulted while writing.

## Behaviour was observed by running the old version

Signatures and tests do not fix everything callers can see. The old crate was exported to a
scratch directory with `git archive` (not opened), compiled as a dependency of throwaway
programs with compiler warnings suppressed, and called from outside. That established: error
variants, fields and message strings; the order of input checks; derived traits; the meaning of
`nnz()` and `flops()`; the value of `suggested_shift`; the shift retry sequence; and what
collapsed columns look like in the reporting mode. Its `amd` panics on out-of-range input, and
the panic message printed a file name and line numbers, but no code.

After the new code was written and passing, the old build was also used as a black box for a
randomised comparison of results and for speed measurements. The speed figures led to two short
cuts in the new code (assembly in natural order, and single-column panels); they came from
timing the new code, not from anything in the old.

## Design

- **Factorization** (`layout.rs`, `panels.rs`): left-looking supernodal. The column structures
  come from the set identity
  `S(j) = pattern of A below j ∪ (S(c) \ {j} for each child c)`; consecutive columns with nested
  structure become dense panels; each panel pulls updates from earlier panels and is then
  factored densely. This replaces the up-looking, row-by-row method the old README describes.
- **Ordering** (`ordering.rs`): approximate minimum degree on a quotient graph, with element
  absorption, supervariable merging, the approximate external degree bound and an assembly-tree
  postorder, written from the description of the method (Amestoy, Davis and Duff, 1996).

## Checks

The repository's existing tests are unchanged. `tests/dense_reference.rs` is new and compares
with a dense `L D Lᵀ` written for it. Unit tests that may have lived inside the old `src/` were
not read, so they were not carried over.

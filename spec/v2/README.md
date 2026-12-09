# RID specification v2

This directory is the language-neutral contract for the first portable RID
kernel. It currently specifies exact finite-set FLIS only. It does not define
the full five-module runtime, benchmark simulator, model-training API, or
statistical safety guarantees.

- [Finite-set FLIS contract](FLIS.md)
- [Canonical pair fixture](fixtures/flis-pair.json)

Python is the research reference. The Rust and TypeScript implementations are
initial prototypes and must pass the same fixtures plus invalid-input tests
before being called conformant. Extend the schema only through reviewed,
versioned changes.

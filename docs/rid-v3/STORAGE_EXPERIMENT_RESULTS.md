# RID v3 CPU Storage Experiment — Results

- **Status:** First controlled CI comparison completed
- **Experiment run:** [GitHub Actions run 49068999191](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/49068999191)
- **Artifact:** [rid-v3-storage-results](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/49068999191/artifacts/16657133260)
- **Code commit:** `e98c6b696bdb6eec187170e96a8177d70b4e1e7c8b448148b614fd72104d55cd`
- **Environment:** CPython 3.12.16, Linux x86_64, little-endian, GitHub-hosted Ubuntu runner
- **Method:** 2 warm-ups, 7 measured repetitions; reported values are medians

## 1. Results

### 1.1 One million elements

| Candidate | Reported storage bytes | Allocation + initialization | Sequential read | Elementwise add |
|---|---:|---:|---:|---:|
| Python list | 32,448,728 | 15.627 ms | 183.599 ms | 496.905 ms |
| `array.array('d')` | 8,183,816 | 57.845 ms | 206.935 ms | 583.337 ms |
| `bytearray` + `struct` | 8,000,057 | 169.406 ms | 410.312 ms | 1,165.278 ms |

### 1.2 Memory and operation trend

| Elements | List bytes | Array bytes | Byte buffer bytes | List add | Array add | Byte buffer add |
|---:|---:|---:|---:|---:|---:|---:|
| 1,000 | 32,856 | 8,320 | 8,057 | 0.532 ms | 0.553 ms | 1.108 ms |
| 10,000 | 325,176 | 80,760 | 80,057 | 4.780 ms | 5.505 ms | 11.663 ms |
| 100,000 | 3,200,984 | 816,640 | 800,057 | 49.766 ms | 56.215 ms | 116.034 ms |
| 1,000,000 | 32,448,728 | 8,183,816 | 8,000,057 | 496.905 ms | 583.337 ms | 1,165.278 ms |

The matrix multiplication workload is deliberately capped at 32×32; its timing is a small fixed reference-loop check, not a scaling benchmark. The 1,000-element run uses 31×31.

## 2. Interpretation

1. **Python list:** fastest in the current pure-Python read/add loops, but uses roughly four times the reported storage bytes of the packed candidates at one million elements. It stores Python object references and Python float objects, not a packed homogeneous numeric buffer.
2. **`array.array('d')`:** substantially reduces reported memory versus the list and provides typed contiguous storage through the standard-library buffer protocol. In these Python-level loops it is modestly slower than the list. That is expected to be relevant: this experiment does not include native kernels, vectorized buffer operations, or compiled loops.
3. **`bytearray` + `struct`:** offers explicit little-endian binary64 encoding, but element access and the measured operations are materially slower because each access packs or unpacks values. Its allocation path is also slower.
4. The results are from one hosted runner and one CPython version. They are not cross-platform performance claims. `sys.getsizeof` reports the candidate's measured in-process storage footprint, not total process peak RSS.

## 3. Phase 0 decision

Select `array.array('d')` as the **provisional reference storage for the next RID v3 CPU tensor prototype**, subject to these constraints:

- Construction must verify an 8-byte `array('d')` item size and the host Python float binary64 parameters before exposing a RID float64 dtype.
- The storage API remains behind a RID-owned interface; callers must not receive casual access to mutable raw storage.
- In-memory values use host-native representation. Portable serialization must define its own canonical byte order and must not dump native storage bytes blindly.
- The Python list remains a correctness/reference baseline in tests, not the production storage candidate.
- The byte-buffer implementation remains useful as an explicit-endian serialization/reference experiment, not the default element-access backend.
- This decision makes no performance claim. Native/optimized kernels must be benchmarked separately against transparent reference kernels.

Revisit the decision if native-kernel integration, alternate dtypes, platform support, or profiling reveals a better fit. The decision is limited to the Phase 0 prototype and does not commit RID to a permanent storage backend.

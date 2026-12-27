# Server environment (sanitised summary)

- GPU: NVIDIA RTX 5000 Ada Generation, 32,760 MiB VRAM; driver 620.70.10; CUDA UMD 13.5
- OS: Linux 7.0.0-44-generic x86_64 (glibc 2.39); Python 3.12.3
- NumPy 2.5.5, SciPy 1.18.1, Matplotlib 3.11.2, PennyLane 0.45.1
- Devices: `lightning.gpu` (pure statevector), `default.mixed` CPU (depolarising noise)
- Note: timings were not taken on an idle GPU (other processes resident).

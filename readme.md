# Vectorization vs Loops in Machine Learning

This project demonstrates how **vectorization** drastically improves performance in machine learning workloads by eliminating Python loops and leveraging low-level linear algebra optimizations.

## 🚀 Key Concepts
- Vectorization vs Python loops
- SIMD (Single Instruction, Multiple Data)
- BLAS-accelerated NumPy operations
- Cache-efficient memory access
- Vectorized Gradient Descent

## 🧪 Experiment
We compare:
- Loop-based linear regression prediction
- Vectorized NumPy-based prediction

### Results (100,000 samples, 10 features)
- Loop execution time: ~0.23s
- Vectorized execution time: ~0.0014s
- Speedup: **~160×**

## 🧠 Why Vectorization Matters
Vectorized operations are executed in optimized C/Fortran kernels that:
- Use SIMD CPU instructions (AVX)
- Minimize cache misses
- Remove Python interpreter overhead
- Enable GPU acceleration in modern ML frameworks

## 📂 Files
- `ve

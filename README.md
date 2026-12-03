# Computación Paralela · Actividad 4: Suma de vectores en CUDA

Actividad de la materia Computación Paralela (UPS Cuenca). Suma elemento a elemento de dos vectores en GPU, en dos variantes:

| Carpeta | N | Lanzamiento | Idea |
|---|---|---|---|
| `SumaVectores/` | 10 | `<<<1, N>>>` | un hilo por elemento, índice = `threadIdx.x` |
| `SumaGrandesVectores/` | 33 × 1024 | `<<<128, 128>>>` | vector más grande que los hilos lanzados: *grid-stride loop* (`tid += blockDim.x * gridDim.x`) |

```bash
nvcc SumaVectores/main.cu -o suma && ./suma
nvcc SumaGrandesVectores/main.cu -o suma_grande && ./suma_grande   # requiere GPU NVIDIA
```

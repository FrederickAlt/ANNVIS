Use
```
nvcc -Xcompiler -fPIC -shared -arch=native -o poly_cutter.so cuda/poly_cutter.cu -O3 -Xptxas -O3 -arch=native
```
to compile the *poly_cutter* kernel and 
```
nvcc -Xcompiler -fPIC -shared -arch=native -o intersect_count.so cuda/intersect_count.cu -O3 -Xptxas -O3 -arch=native
```
to compile the *intersect_counter* kernel.

For debugging turn off optimization flags.
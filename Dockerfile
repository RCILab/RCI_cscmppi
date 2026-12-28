# CSC-MPPI (IROS 2025), headless trials on the CPU.
#   docker build -t cscmppi .
#   docker run --rm --init --network none cscmppi
# RAPIDS cuml is replaced by a small package that forwards to scikit-learn's DBSCAN (docker/shim).
FROM python:3.10.18-slim-bookworm
RUN pip install --no-cache-dir jax==0.5.3 jaxlib==0.5.3 numpy==2.2.6 scipy==1.15.3 scikit-learn==1.6.1 matplotlib==3.10.3
WORKDIR /app
COPY . /app
ENV PYTHONPATH=/app:/app/docker/shim PYTHONDONTWRITEBYTECODE=1 JAX_PLATFORMS=cpu MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mpl \
    OMP_NUM_THREADS=1 XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
RUN useradd -m -u 1001 runner
USER runner
CMD ["bash", "docker/demo.sh"]

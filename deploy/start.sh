#!/bin/sh
# Container entry point: start the API and the web app in the background, nginx in the foreground.
# If either background process dies the container stops, so the host restarts it instead of serving a half-dead app.
set -e

# Cap threading on memory-constrained free servers (Render Free: 0.1 CPU, 512 MB RAM).
# LightGBM and XGBoost already use n_jobs=1; these env vars prevent OpenMP/BLAS
# from spawning extra threads behind the scenes.
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}

uvicorn app.api:app --host 127.0.0.1 --port 8000 &
API_PID=$!

streamlit run app/streamlit_app.py --server.port 8501 --server.address 127.0.0.1 \
    --server.headless true --server.enableXsrfProtection true --server.enableCORS false \
    --browser.gatherUsageStats false --client.showErrorDetails none &
UI_PID=$!

# If Render provides a $PORT environment variable, update nginx config to listen on it
if [ -n "$PORT" ]; then
    sed -i "s/listen [0-9]\+;/listen $PORT;/g" /app/deploy/nginx.conf 2>/dev/null || true
fi

nginx -c /app/deploy/nginx.conf -g 'daemon off;' &
NGINX_PID=$!

# wait for the first process to exit, then stop everything
while kill -0 $API_PID $UI_PID $NGINX_PID 2>/dev/null; do sleep 2; done
kill $API_PID $UI_PID $NGINX_PID 2>/dev/null || true
exit 1

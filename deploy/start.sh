#!/bin/sh
# Container entry point: start the API and the web app in the background, nginx in the foreground.
# If either background process dies the container stops, so Spaces restarts it instead of serving a half-dead app.
set -e

uvicorn app.api:app --host 127.0.0.1 --port 8000 &
API_PID=$!

# XSRF protection is off because Spaces shows the app inside an iframe, where Streamlit's upload check fails.
# Uploads are still protected by the login: every action needs a verified Supabase session.
streamlit run app/streamlit_app.py --server.port 8501 --server.address 127.0.0.1 \
    --server.headless true --server.enableXsrfProtection false --server.enableCORS false \
    --browser.gatherUsageStats false --client.showErrorDetails none &
UI_PID=$!

nginx -c /app/deploy/nginx.conf -g 'daemon off;' &
NGINX_PID=$!

# wait for the first process to exit, then stop everything
while kill -0 $API_PID $UI_PID $NGINX_PID 2>/dev/null; do sleep 2; done
kill $API_PID $UI_PID $NGINX_PID 2>/dev/null || true
exit 1

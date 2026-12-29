# syntax=docker/dockerfile:1.7

# ---------------------------------------------------------------------------
# Stage 1: Reproducible Vite production build (Node 22 + npm ci)
# ---------------------------------------------------------------------------
FROM node:24-alpine AS builder

WORKDIR /build

COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci

COPY frontend/ ./

ARG VITE_DUAL_BOOST=false
ENV VITE_DUAL_BOOST=${VITE_DUAL_BOOST}
ARG VITE_SUPPORT_EMAIL=""
ENV VITE_SUPPORT_EMAIL=${VITE_SUPPORT_EMAIL}
# Same-origin browser requests proxied by Nginx (/api/v1 -> http://api:8000/api/v1)
ENV VITE_API_BASE=/api/v1

RUN npm run build

# ---------------------------------------------------------------------------
# Stage 2: Lightweight non-root Nginx static server + /api reverse proxy
# ---------------------------------------------------------------------------
FROM nginxinc/nginx-unprivileged:1.30-alpine3.24-slim AS runtime

USER root
RUN apk upgrade --no-cache
USER nginx

COPY docker/nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=builder --chown=nginx:nginx /build/dist /usr/share/nginx/html

EXPOSE 8080

HEALTHCHECK --interval=15s --timeout=3s --start-period=10s --retries=3 \
  CMD wget -q -O /dev/null http://127.0.0.1:8080/healthz || exit 1

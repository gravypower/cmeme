FROM rust:1-slim-trixie AS build
WORKDIR /src
# g++ provides libstdc++ for ONNX Runtime, which is linked in statically; the
# rest is for the crates that download it.
RUN apt-get update && apt-get install -y --no-install-recommends g++ make pkg-config libssl-dev
# Build the dependencies on their own so code changes don't rebuild them.
COPY Cargo.toml Cargo.lock ./
RUN mkdir src && echo 'fn main() {}' > src/main.rs && touch src/lib.rs \
    && cargo build --release --locked && rm -r src
COPY src ./src
COPY assets ./assets
RUN touch src/main.rs src/lib.rs && cargo build --release --locked

FROM debian:trixie-slim
RUN apt-get update && apt-get install -y --no-install-recommends libstdc++6 libssl3t64 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY --from=build /src/target/release/cmeme-api /usr/local/bin/
ENV HOST=0.0.0.0 MODELS_DIR=/app/models
EXPOSE 8001
CMD ["cmeme-api"]

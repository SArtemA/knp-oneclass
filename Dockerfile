ARG SDK=knp-oneclass:sklearn
FROM ${SDK} AS build
COPY cpp /src/cpp
ARG SANITIZE=OFF
RUN cmake -S /src/cpp -B /build -DCMAKE_BUILD_TYPE=Release -DKNP_SANITIZE=${SANITIZE} \
    && cmake --build /build -j1 && ctest --test-dir /build --output-on-failure
WORKDIR /src
COPY pyproject.toml README.md ./
COPY src ./src
RUN python3 -m pip wheel --no-build-isolation --no-deps -w /wheels .
FROM ${SDK}
COPY --from=build /build/oneclass_runner /build/reference /usr/local/bin/
COPY --from=build /wheels /wheels
RUN python3 -m pip install --target /opt/package --no-index --no-deps /wheels/*.whl
WORKDIR /app
COPY benchmarks ./benchmarks
COPY tests ./tests
COPY examples ./examples
ENV OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/opt/package:/opt/ml:/app/benchmarks PATH=/opt/package/bin:${PATH}
ENTRYPOINT ["knp-oneclass"]
CMD ["--help"]

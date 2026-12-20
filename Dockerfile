FROM knp-oneclass:sklearn AS build
COPY cpp /src/cpp
RUN cmake -S /src/cpp -B /build -DCMAKE_BUILD_TYPE=Release && cmake --build /build -j1
FROM knp-oneclass:sklearn
WORKDIR /opt/oneclass
COPY --from=build /build/oneclass_runner /build/reference ./
COPY *.py ./
ENV OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
ENTRYPOINT ["python3", "-Bu"]
CMD ["compare_digits.py"]

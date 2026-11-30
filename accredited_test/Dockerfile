# 시험 스크립트 B 실행 환경. 소스 코드는 이미지에 넣지 않고 실행할 때 /work로 연결한다.
# 그래서 시험원이 확인한 저장소의 코드가 그대로 실행된다.
# miniforge3 이미지는 linux/arm64(Apple Silicon)와 linux/amd64를 모두 제공한다.
FROM condaforge/miniforge3:26.9.4-2

COPY environment.yml /tmp/environment.yml
RUN conda env create --file /tmp/environment.yml \
 && conda clean --all --yes \
 && rm /tmp/environment.yml

ENV PATH=/opt/conda/envs/meshinterp-test/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8

WORKDIR /work
CMD ["python", "accredited_test/test_b.py"]

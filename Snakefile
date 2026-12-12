configfile: "config.yaml"

rule all:
    input:
        "results/detection_table.csv",
        "results/fig_features.pdf",
        "results/fig_cusum.pdf",
        "results/fig_fit.pdf",

rule download:
    output: directory("data/raw")
    shell: "mkdir -p {output} && kaggle datasets download -d vinayak123tyagi/bearing-dataset -p {output} --unzip"

rule features:
    input: "data/raw"
    output: "results/features.csv"
    threads: 4
    shell: "python -m src.features --raw {input} --out {output} --channel {config[channel]} --workers {threads}"

rule detect:
    input: "results/features.csv"
    output:
        table="results/detection_table.csv",
        series="results/cusum_series.csv",
        fits="results/fit_params.csv",
    shell: "python -m src.detect --features {input} --n-base {config[n_base]} --k {config[k]} --alpha {config[alpha]} --table {output.table} --series {output.series} --fits {output.fits}"

rule plots:
    input: "results/features.csv", "results/detection_table.csv", "results/cusum_series.csv", "results/fit_params.csv"
    output: "results/fig_features.pdf", "results/fig_cusum.pdf", "results/fig_fit.pdf"
    shell: "python -m src.plots --features {input[0]} --table {input[1]} --series {input[2]} --fits {input[3]} --out-dir results"
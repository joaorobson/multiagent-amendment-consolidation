import argparse
from pathlib import Path
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Verifica quais avulsos iniciais e autógrafos das proposições de um dataset "
            "ainda não estão presentes na pasta alvo."
        )
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("data/datasets/experiments_2"),
        help="Pasta contendo proposicoes.parquet, normas.parquet, emendas.parquet e relatorios.parquet.",
    )
    parser.add_argument(
        "--prontos-dir",
        type=Path,
        default=Path("data/proposicoes/txts_ajustados_2020_95/prontos"),
        help="Pasta de destino onde os .txt prontos devem estar.",
    )
    parser.add_argument(
        "--search-root",
        type=Path,
        default=Path("data/proposicoes"),
        help="Raiz para localizar se o arquivo já existe em alguma outra subpasta.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    proposicoes = pd.read_parquet(args.dataset_dir / "proposicoes.parquet")
    proposicoes = proposicoes[proposicoes["tipo"] != "Veto"].sort_values(
        ["urn_norma", "data_apresentacao"]
    )

    prontos_dir = args.prontos_dir
    search_root = args.search_root

    # Indexa todos os .txt existentes em search_root para mostrar onde já existem (se existirem)
    existing_elsewhere: dict[str, list[str]] = {}
    if search_root.exists():
        for p in search_root.rglob("*.txt"):
            existing_elsewhere.setdefault(p.name, []).append(str(p))

    missing_rows: list[dict] = []
    present_count = 0
    total_expected = len(proposicoes) * 2

    for row in proposicoes.itertuples():
        pid = int(row.id)
        for prefix in ("avulso_inicial", "autografo"):
            filename = f"{prefix}_{pid}.txt"
            target_path = prontos_dir / filename
            if target_path.exists():
                present_count += 1
            else:
                elsewhere = [
                    p for p in existing_elsewhere.get(filename, [])
                    if Path(p).resolve() != target_path.resolve()
                ]
                missing_rows.append(
                    {
                        "id_proposicao": pid,
                        "urn_norma": row.urn_norma,
                        "tipo": row.tipo,
                        "nome": getattr(row, "nome", ""),
                        "arquivo_faltante": filename,
                        "encontrado_em": " | ".join(elsewhere) if elsewhere else "NAO_ENCONTRADO",
                    }
                )

    print(f"Dataset     : {args.dataset_dir} ({len(proposicoes)} proposições, {proposicoes['urn_norma'].nunique()} normas)")
    print(f"Pasta alvo  : {prontos_dir}")
    print(f"Presentes   : {present_count}/{total_expected}")
    print(f"Faltantes   : {len(missing_rows)}/{total_expected}\n")

    if missing_rows:
        df_missing = pd.DataFrame(missing_rows)
        pd.set_option("display.max_rows", 200)
        pd.set_option("display.max_columns", 10)
        pd.set_option("display.width", 220)
        pd.set_option("display.max_colwidth", 80)
        print(df_missing.to_string(index=False))

        out_csv = args.dataset_dir / "arquivos_faltantes.csv"
        df_missing.to_csv(out_csv, index=False, encoding="utf-8")
        print(f"\nLista salva em: {out_csv}")
    else:
        print("Todos os avulsos iniciais e autógrafos já estão na pasta alvo!")


if __name__ == "__main__":
    main()

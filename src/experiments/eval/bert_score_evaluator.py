import torch
from typing import List, Dict, Union
from bert_score import BERTScorer

from .base_evaluator import BaseEvaluator


class BERTScoreEvaluator(BaseEvaluator):

    def __init__(
        self,
        lexml_parser,
        name,
        model_type: str = "Itau-Unibanco/NorBERTo-large",
        num_layers: int = 28,
        batch_size: int = 4
    ):
        """
        Avaliador de similaridade semântica usando BERTScore.

        O alinhamento dos artigos é realizado pelo parser LexML.
        Artigos ausentes em um dos XMLs são ignorados no cálculo
        semântico, pois não possuem par comparável.

        A avaliação estrutural é realizada separadamente pelo XMLDiff.
        """
        super().__init__(name)

        self.lexml_parser = lexml_parser
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.batch_size = batch_size

        print(f"Carregando {model_type} no dispositivo: {self.device}...")

        self.scorer = BERTScorer(
            model_type=model_type,
            device=self.device,
            lang="pt",
            num_layers=num_layers,
            use_fast_tokenizer=True,
        )

    def eval(
        self,
        txt: str,
        txt_ref: str
    ) -> Dict[str, Union[float, int, List[Dict]]]:
        """
        Avalia a similaridade semântica entre os artigos de um XML
        gerado e um XML de referência.

        Artigos são alinhados pelos IDs LexML.

        Artigos ausentes em um dos XMLs não são enviados ao BERTScore.
        As médias são calculadas exclusivamente sobre pares comparáveis.

        Returns:
            Dict contendo:
                - Precisao_Media
                - Recall_Medio
                - F1_Score_Medio
                - Artigos_Comparaveis
                - Artigos_Ignorados
                - Scores_Individuais
        """

        # 1. Alinhamento dos artigos
        txts, txts_ref = self.lexml_parser.alinhar_artigos(
            txt,
            txt_ref
        )

        if not txts:
            raise ValueError(
                "Nenhum artigo encontrado para avaliação."
            )

        if len(txts) != len(txts_ref):
            raise ValueError(
                "O alinhamento retornou listas de tamanhos diferentes."
            )

        # 2. Identificação dos pares comparáveis
        indices_validos = [
            i
            for i, (cand, ref) in enumerate(zip(txts, txts_ref))
            if cand.strip() and ref.strip()
        ]

        indices_ignorados = [
            i
            for i, (cand, ref) in enumerate(zip(txts, txts_ref))
            if not cand.strip() or not ref.strip()
        ]

        candidatos = [
            txts[i]
            for i in indices_validos
        ]

        referencias = [
            txts_ref[i]
            for i in indices_validos
        ]

        # 3. Avaliação semântica
        if candidatos:

            P, R, F1 = self.scorer.score(
                candidatos,
                referencias,
                batch_size=self.batch_size
            )

            P = P.cpu()
            R = R.cpu()
            F1 = F1.cpu()

            precisao_media = P.mean().item()
            recall_medio = R.mean().item()
            f1_medio = F1.mean().item()

        else:
            # Nenhum artigo possui par comparável
            P = torch.tensor([])
            R = torch.tensor([])
            F1 = torch.tensor([])

            precisao_media = 0.0
            recall_medio = 0.0
            f1_medio = 0.0

        # 4. Scores individuais dos artigos comparáveis
        scores_validos = {
            idx: {
                "Precisao": round(p.item(), 4),
                "Recall": round(r.item(), 4),
                "F1_Score": round(f.item(), 4)
            }
            for idx, p, r, f in zip(indices_validos, P, R, F1)
        }

        # 5. Reconstrução na ordem original do alinhamento
        scores_individuais = []

        for i in range(len(txts)):

            if i in scores_validos:
                scores_individuais.append({
                    "Indice": i,
                    "Status": "comparavel",
                    **scores_validos[i]
                })

            else:
                scores_individuais.append({
                    "Indice": i,
                    "Status": "ignorado",
                    "Precisao": None,
                    "Recall": None,
                    "F1_Score": None
                })

        # 6. Resultado
        return {
            "Precisao_Media": round(precisao_media, 4),
            "Recall_Medio": round(recall_medio, 4),
            "F1_Score_Medio": round(f1_medio, 4),

            "Total_Artigos_Alinhados": len(txts),
            "Artigos_Comparaveis": len(indices_validos),
            "Artigos_Ignorados": len(indices_ignorados),

            "Scores_Individuais": scores_individuais
        }
from dataclasses import dataclass, field
import difflib
from typing import Optional

from lxml import etree

from experiments.lexml.lexml_parser_wrapper import LexMLParserWrapper
from models import AlteracaoDispositivo, TipoAlteracao

LEXML_NS = "http://www.lexml.gov.br/1.0"
LEXML_NSMAP = {"lex": LEXML_NS}

# Agrupadores estruturais cujos IDs NÃO devem ser propagados como prefixo
# para dispositivos de nível de artigo ou sub-agrupadores no padrão LexML.
GROUPING_TAGS = {
    "Articulacao",
    "Parte",
    "Livro",
    "Titulo",
    "Capitulo",
    "Secao",
    "Subsecao",
}

# Pais válidos para cada tipo de nó dispositivo no padrão LexML.
VALID_PARENTS: dict[str, set[str]] = {
    "Artigo": GROUPING_TAGS | {"Alteracao"},
    "Caput": {"Artigo", "Alteracao"},
    "Paragrafo": {"Artigo", "Alteracao"},
    "Inciso": {"Caput", "Paragrafo", "Alteracao"},
    "Alinea": {"Inciso", "Alteracao"},
    "Item": {"Alinea", "Alteracao"},
    "Pena": {"Artigo", "Caput", "Paragrafo", "Alteracao"},
    "Omissis": GROUPING_TAGS | {"Artigo", "Caput", "Paragrafo", "Inciso", "Alinea", "Item", "Alteracao"},
    "Parte": {"Articulacao"},
    "Livro": {"Articulacao", "Parte"},
    "Titulo": {"Articulacao", "Parte", "Livro"},
    "Capitulo": {"Articulacao", "Parte", "Livro", "Titulo"},
    "Secao": {"Articulacao", "Parte", "Livro", "Titulo", "Capitulo"},
    "Subsecao": {"Articulacao", "Parte", "Livro", "Titulo", "Capitulo", "Secao"},
}

# Filhos diretos válidos quando uma operação ADITIVA aponta para o nó container
# (ex.: adicionar um Paragrafo apontando para id_lexml="art6").
VALID_DIRECT_CHILDREN: dict[str, set[str]] = {
    "Articulacao": {"Parte", "Livro", "Titulo", "Capitulo", "Secao", "Subsecao", "Artigo"},
    "Parte": {"Livro", "Titulo", "Capitulo", "Secao", "Subsecao", "Artigo"},
    "Livro": {"Titulo", "Capitulo", "Secao", "Subsecao", "Artigo"},
    "Titulo": {"Capitulo", "Secao", "Subsecao", "Artigo"},
    "Capitulo": {"Secao", "Subsecao", "Artigo"},
    "Secao": {"Subsecao", "Artigo"},
    "Subsecao": {"Artigo"},
    "Artigo": {"Paragrafo", "Pena"},
    "Caput": {"Inciso", "Alteracao"},
    "Paragrafo": {"Inciso", "Alteracao"},
    "Inciso": {"Alinea", "Alteracao"},
    "Alinea": {"Item"},
    "Alteracao": {"Artigo", "Paragrafo", "Inciso", "Alinea", "Item", "Omissis"},
}


@dataclass
class ApplyResult:
    """Resultado estruturado da aplicação de uma AlteracaoDispositivo na árvore LexML."""

    success: bool
    xml: str
    error_code: Optional[str] = None
    error_message: Optional[str] = None
    candidate_ids: list[str] = field(default_factory=list)
    inserted_ids: list[str] = field(default_factory=list)


class LexMLTreeEditor:
    """
    Manipulador determinístico de árvores XML no padrão LexML.

    Centraliza a integração com `LexMLParserWrapper.parse_articulacao`,
    garantindo namespace LexML consistente, prefixação correta de IDs
    (sem vazar IDs de agrupadores como Capitulo/Secao para Artigo) e
    validação hierárquica com diagnósticos detalhados para ciclos de
    autocorreção multiagente.
    """

    def __init__(self, lexml_parser: LexMLParserWrapper) -> None:
        self.lexml_parser = lexml_parser
        self.xml_parser = etree.XMLParser(remove_blank_text=True, encoding="utf-8")

    # ------------------------------------------------------------------
    # Utilitários de inspeção da árvore XML
    # ------------------------------------------------------------------

    def parse_tree(self, xml_string: str) -> etree._Element:
        clean = xml_string.strip()
        start = clean.find("<")
        if start > 0:
            clean = clean[start:]
        return etree.fromstring(clean.encode("utf-8"), parser=self.xml_parser)

    def serialize_tree(self, tree: etree._Element) -> str:
        etree.cleanup_namespaces(tree)
        return etree.tostring(
            tree,
            encoding="utf-8",
            xml_declaration=True,
            pretty_print=True,
        ).decode("utf-8")

    def list_valid_ids(self, xml_string: str) -> list[str]:
        """Lista todos os atributos `id` existentes dentro de <Articulacao>."""
        tree = self.parse_tree(xml_string)
        ids = tree.xpath(".//*[local-name()='Articulacao']//*[@id]/@id")
        if not ids:
            ids = tree.xpath("//*[@id]/@id")
        return [str(i) for i in ids]

    def find_closest_ids(self, target_id: str, xml_string: str, top_k: int = 10) -> list[str]:
        """Encontra os IDs LexML válidos mais próximos de `target_id`."""
        valid_ids = self.list_valid_ids(xml_string)
        if not valid_ids:
            return []

        matches: list[str] = []
        # 1. Prefixo do artigo (ex.: art6_... se target_id começar com art6)
        prefix = target_id.split("_")[0] if target_id else ""
        if prefix:
            same_prefix = [vid for vid in valid_ids if vid == prefix or vid.startswith(f"{prefix}_")]
            matches.extend(same_prefix[:top_k])

        # 2. Similaridade por difflib
        fuzzy = difflib.get_close_matches(target_id or "", valid_ids, n=top_k, cutoff=0.35)
        for cand in fuzzy:
            if cand not in matches:
                matches.append(cand)

        if not matches:
            return valid_ids[:top_k]
        return matches[:top_k]

    def extract_device_snippet(self, xml_string: str, id_lexml: str) -> Optional[str]:
        """Extrai o trecho XML de um dispositivo específico (ou None se não existir)."""
        try:
            tree = self.parse_tree(xml_string)
            nodes = tree.xpath("//*[@id=$target_id]", target_id=id_lexml)
            if not nodes:
                return None
            return etree.tostring(nodes[0], encoding="utf-8", pretty_print=True).decode("utf-8")
        except Exception:
            return None

    def xml_to_plain_text(self, xml_string: str) -> str:
        """
        Extrai o texto legislativo legível (ParteInicial + Articulacao) de um XML LexML,
        preservando aspas (`abreAspas`/`fechaAspas`), `notaAlteracao` (ex.: (NR)),
        `textoOmitido` e `<Omissis>` em blocos `<Alteracao>`.
        """
        tree = self.parse_tree(xml_string)
        lines: list[str] = []

        # ParteInicial (ignora epígrafe placeholder gerada por --prof-epigrafe-opcional)
        for tag in ("Epigrafe", "Ementa", "Preambulo"):
            for elem in tree.xpath(f".//*[local-name()='{tag}']"):
                text = " ".join(t.strip() for t in elem.itertext() if t.strip())
                if not text:
                    continue
                if tag == "Epigrafe" and "LEXML_EPIGRAFE_" in text:
                    continue
                lines.append(text)

        def _decorate_quotes(text: str, elem: etree._Element) -> str:
            if elem.get("abreAspas") == "s":
                text = f'"{text}'
            if elem.get("fechaAspas") == "s":
                text = f'{text}"'
            nota = elem.get("notaAlteracao")
            if nota:
                text = f"{text} ({nota})"
            return text

        articulacao_nodes = tree.xpath(".//*[local-name()='Articulacao']")
        root_scope = articulacao_nodes[0] if articulacao_nodes else tree

        for elem in root_scope.iter():
            local = etree.QName(elem).localname
            if local == "Omissis":
                omissis_txt = _decorate_quotes("...........................................................................", elem)
                lines.append(omissis_txt)
            elif local == "Artigo":
                rotulo = " ".join(r.strip() for r in elem.xpath("./*[local-name()='Rotulo']/text()") if r.strip())
                caputs = elem.xpath("./*[local-name()='Caput']")
                caput_elem = caputs[0] if caputs else None
                if caput_elem is not None and caput_elem.get("textoOmitido") == "s":
                    p_txt = "..........................................................................."
                elif caput_elem is not None:
                    caput_p = caput_elem.xpath("./*[local-name()='p']")
                    p_txt = " ".join(" ".join(t.strip() for t in p.itertext() if t.strip()) for p in caput_p)
                else:
                    p_txt = ""
                combined = f"{rotulo} {p_txt}".strip()
                if combined:
                    combined = _decorate_quotes(combined, elem)
                    if caput_elem is not None:
                        combined = _decorate_quotes(combined, caput_elem)
                    lines.append(combined)
            elif local in GROUPING_TAGS and local != "Articulacao":
                rotulo = " ".join(r.strip() for r in elem.xpath("./*[local-name()='Rotulo']/text()") if r.strip())
                nome = elem.xpath("./*[local-name()='NomeAgrupador']")
                nome_txt = " ".join(" ".join(t.strip() for t in n.itertext() if t.strip()) for n in nome)
                combined = f"{rotulo} {nome_txt}".strip()
                if combined:
                    lines.append(_decorate_quotes(combined, elem))
            elif local in {"Paragrafo", "Inciso", "Alinea", "Item", "Pena"}:
                rotulo = " ".join(r.strip() for r in elem.xpath("./*[local-name()='Rotulo']/text()") if r.strip())
                if elem.get("textoOmitido") == "s":
                    p_txt = "..........................................................................."
                else:
                    direct_p = elem.xpath("./*[local-name()='p']")
                    p_txt = " ".join(" ".join(t.strip() for t in p.itertext() if t.strip()) for p in direct_p)
                combined = f"{rotulo} {p_txt}".strip()
                if combined:
                    lines.append(_decorate_quotes(combined, elem))

        return "\n\n".join(lines)

    # ------------------------------------------------------------------
    # Aplicação de AlteracaoDispositivo
    # ------------------------------------------------------------------

    def apply_change(
        self,
        change: AlteracaoDispositivo,
        xml_string: str,
        *,
        strict_hierarchy: bool = True,
    ) -> ApplyResult:
        """
        Aplica uma `AlteracaoDispositivo` no XML LexML e retorna `ApplyResult`.
        Nunca lança exceção silenciosamente: erros viram `ApplyResult(success=False, ...)`.
        """
        if not change.id_lexml or not change.id_lexml.strip():
            return ApplyResult(
                success=False,
                xml=xml_string,
                error_code="MISSING_ID_LEXML",
                error_message="Alteração sem `id_lexml` definido.",
                candidate_ids=self.list_valid_ids(xml_string)[:15],
            )

        target_id = change.id_lexml.strip()

        try:
            tree = self.parse_tree(xml_string)
        except Exception as exc:
            return ApplyResult(
                success=False,
                xml=xml_string,
                error_code="INVALID_BASE_XML",
                error_message=f"Erro ao fazer parse do XML base: {exc}",
            )

        target_elements = tree.xpath("//*[@id=$target_id]", target_id=target_id)
        if not target_elements:
            return ApplyResult(
                success=False,
                xml=xml_string,
                error_code="ID_NOT_FOUND",
                error_message=f"Elemento com id '{target_id}' não encontrado no XML atual.",
                candidate_ids=self.find_closest_ids(target_id, xml_string),
            )

        target = target_elements[0]
        parent = target.getparent()
        if parent is None:
            return ApplyResult(
                success=False,
                xml=xml_string,
                error_code="NO_PARENT_NODE",
                error_message=f"Elemento '{target_id}' não possui nó pai na árvore XML.",
            )

        target_tag = etree.QName(target).localname
        parent_tag = etree.QName(parent).localname

        # 1. SUPRESSIVA
        if change.tipo == TipoAlteracao.SUPRESSIVA:
            parent.remove(target)
            return ApplyResult(
                success=True,
                xml=self.serialize_tree(tree),
            )

        # 2. MODIFICATIVA / ADITIVA -> precisa de paragrafos_xhtml + parse_articulacao
        if not change.paragrafos_xhtml:
            return ApplyResult(
                success=False,
                xml=xml_string,
                error_code="EMPTY_PARAGRAFOS",
                error_message=(
                    f"`paragrafos_xhtml` vazio para operação {change.tipo.value} "
                    f"no dispositivo '{target_id}'."
                ),
            )

        # Garante que nenhuma linha contenha \n concatenado indevidamente
        sanitized_paragraphs: list[str] = []
        for item in change.paragrafos_xhtml:
            if not item:
                continue
            for subline in item.splitlines():
                stripped = subline.strip()
                if stripped:
                    sanitized_paragraphs.append(stripped)

        if not sanitized_paragraphs:
            return ApplyResult(
                success=False,
                xml=xml_string,
                error_code="EMPTY_PARAGRAFOS",
                error_message=f"`paragrafos_xhtml` só contém espaços em branco para '{target_id}'.",
            )

        try:
            change_xml = self.lexml_parser.parse_articulacao(sanitized_paragraphs)
        except Exception as exc:
            return ApplyResult(
                success=False,
                xml=xml_string,
                error_code="PARSER_ERROR",
                error_message=f"Erro no LexMLParserWrapper.parse_articulacao: {exc}",
            )

        if not change_xml or not change_xml.strip():
            return ApplyResult(
                success=False,
                xml=xml_string,
                error_code="EMPTY_PARSER_OUTPUT",
                error_message=f"`parse_articulacao` retornou vazio para '{target_id}'.",
            )

        try:
            fragment_root = self.parse_tree(change_xml)
        except Exception as exc:
            return ApplyResult(
                success=False,
                xml=xml_string,
                error_code="INVALID_FRAGMENT_XML",
                error_message=f"XML inválido retornado por `parse_articulacao`: {exc}",
            )

        new_nodes = list(fragment_root)
        if not new_nodes:
            return ApplyResult(
                success=False,
                xml=xml_string,
                error_code="NO_NODES_IN_FRAGMENT",
                error_message=f"Nenhum nó dispositivo encontrado no fragmento XML para '{target_id}'.",
            )

        # Detecta caso comum de parse_articulacao retornar apenas <p> solto sem rótulo
        first_new_tag = etree.QName(new_nodes[0]).localname
        if first_new_tag == "p" and target_tag != "p":
            return ApplyResult(
                success=False,
                xml=xml_string,
                error_code="UNRECOGNIZED_DEVICE_LABEL",
                error_message=(
                    f"`parse_articulacao` não reconheceu o rótulo legislativo em `paragrafos_xhtml` "
                    f"(gerou apenas <p> solto ao invés de um dispositivo estruturado compatível com <{target_tag}>). "
                    f"Certifique-se de iniciar cada dispositivo com seu rótulo (ex.: 'Art. 4º-A.', '§ 1º', 'Parágrafo único.', 'I -', 'a)')."
                ),
            )

        # Aplica namespace LexML em todos os novos nós
        for node in new_nodes:
            self._apply_lexml_namespace(node)

        inserted_ids: list[str] = []

        if change.tipo == TipoAlteracao.MODIFICATIVA:
            # Verifica compatibilidade hierárquica: os novos nós devem ser válidos dentro de `parent_tag`
            if strict_hierarchy:
                for node in new_nodes:
                    ntag = etree.QName(node).localname
                    allowed_parents = VALID_PARENTS.get(ntag)
                    if allowed_parents is not None and parent_tag not in allowed_parents:
                        return ApplyResult(
                            success=False,
                            xml=xml_string,
                            error_code="INVALID_HIERARCHY",
                            error_message=(
                                f"Incompatibilidade hierárquica na operação Modificativa: "
                                f"tentativa de substituir <{target_tag} id='{target_id}'> (filho de <{parent_tag}>) "
                                f"por <{ntag}>. Pais válidos para <{ntag}>: {sorted(allowed_parents)}."
                            ),
                            candidate_ids=self.find_closest_ids(target_id, xml_string),
                        )

            self._apply_contextual_prefix(new_nodes, parent, parent_tag)
            target_idx = parent.index(target)
            parent.remove(target)
            for offset, new_node in enumerate(new_nodes):
                parent.insert(target_idx + offset, new_node)
                if new_node.get("id"):
                    inserted_ids.append(new_node.get("id"))

        elif change.tipo == TipoAlteracao.ADITIVA:
            # Caso A: novo nó é filho direto válido do `target` (ex.: adicionar <Paragrafo> em `id_lexml="art6"`)
            # e NÃO é irmão válido de `target` dentro de `parent`.
            can_be_sibling = all(
                (VALID_PARENTS.get(etree.QName(n).localname) is None)
                or (parent_tag in VALID_PARENTS[etree.QName(n).localname])
                for n in new_nodes
            )
            can_be_direct_child = all(
                etree.QName(n).localname in VALID_DIRECT_CHILDREN.get(target_tag, set())
                for n in new_nodes
            )

            if can_be_sibling:
                self._apply_contextual_prefix(new_nodes, parent, parent_tag)
                anchor = target
                for new_node in new_nodes:
                    anchor.addnext(new_node)
                    anchor = new_node
                    if new_node.get("id"):
                        inserted_ids.append(new_node.get("id"))
            elif can_be_direct_child:
                # Inserção como último filho do container `target` (ex.: Parágrafo único dentro de Art. 6º)
                self._apply_contextual_prefix(new_nodes, target, target_tag)
                for new_node in new_nodes:
                    target.append(new_node)
                    if new_node.get("id"):
                        inserted_ids.append(new_node.get("id"))
            else:
                if strict_hierarchy:
                    new_tags = [etree.QName(n).localname for n in new_nodes]
                    return ApplyResult(
                        success=False,
                        xml=xml_string,
                        error_code="INVALID_HIERARCHY",
                        error_message=(
                            f"Incompatibilidade hierárquica na operação Aditiva: "
                            f"não é possível inserir {new_tags} após <{target_tag} id='{target_id}'> "
                            f"(pai <{parent_tag}>) nem como filho direto de <{target_tag}>."
                        ),
                        candidate_ids=self.find_closest_ids(target_id, xml_string),
                    )
                # Modo permissivo (fallback legado)
                self._apply_contextual_prefix(new_nodes, parent, parent_tag)
                anchor = target
                for new_node in new_nodes:
                    anchor.addnext(new_node)
                    anchor = new_node
                    if new_node.get("id"):
                        inserted_ids.append(new_node.get("id"))

        return ApplyResult(
            success=True,
            xml=self.serialize_tree(tree),
            inserted_ids=inserted_ids,
        )

    # ------------------------------------------------------------------
    # Auxiliares internos de namespace e prefixação de IDs
    # ------------------------------------------------------------------

    @staticmethod
    def _apply_lexml_namespace(element: etree._Element) -> None:
        """Garante que todos os elementos do fragmento pertençam ao namespace LexML."""
        ns_prefix = f"{{{LEXML_NS}}}"
        for elem in element.iter():
            if isinstance(elem.tag, str) and not elem.tag.startswith("{"):
                elem.tag = f"{ns_prefix}{elem.tag}"

    @staticmethod
    def _apply_contextual_prefix(
        nodes: list[etree._Element],
        container: etree._Element,
        container_tag: str,
    ) -> None:
        """
        Ajusta IDs gerados isoladamente pelo `parseArticulacao` (ex.: 'inc6', 'par1u')
        para herdarem o prefixo do dispositivo pai no XML original (ex.: 'art6_cpt_inc6').

        Não propaga IDs de agrupadores (Capitulo, Secao, etc.) para Artigos ou outros
        agrupadores, respeitando a convenção oficial de IDs do LexML.
        """
        container_id = container.get("id")
        if not container_id:
            return

        for node in nodes:
            node_tag = etree.QName(node).localname
            if container_tag in GROUPING_TAGS and (node_tag == "Artigo" or node_tag in GROUPING_TAGS):
                continue

            for elem in node.iter():
                current_id = elem.get("id")
                if current_id and not current_id.startswith(f"{container_id}_") and current_id != container_id:
                    elem.set("id", f"{container_id}_{current_id}")

"""One canonical antigen-species token per database value, so two sources can be compared.

`SpeciesPreset` answers "give me this one species"; this module answers the other question, "what
species is this row about", which is what a survey over many species needs and what
`filter_species` cannot provide.

⛔ **The maps are EXACT, per value, and a prefix rule is not an acceptable substitute.** Measured
on the 2026-12-11 IEDB snapshot:

- `SARS-CoV` as a prefix catches 158,081 rows and silently **merges SARS-CoV-2 with SARS-CoV-1**;
  meanwhile 63 SARS-CoV-2 rows are spelled `Severe acute respiratory syndrome coronavirus 2 ...`
  and a `SARS-CoV2` prefix misses them entirely.
- `Human herpesvirus` catches 7 values and 79,961 rows spanning **five different viruses** —
  HSV-1, HSV-2, VZV, EBV and CMV — and it still **misses HHV-6B**, which IEDB spells
  `Human betaherpesvirus 6B`. A prefix can be both too wide and too narrow at once.
- Case is not consistent: `Dengue virus` matches 1 row and `dengue virus` 85; HPV16 is written
  `Human papillomavirus 16` and HPV18 `human papillomavirus 18`.

`filter_species`'s prefix mode is still right for picking **one** species whose spelling you have
checked. It is wrong as a general classifier, which is why this module exists.

⚠️ **The canonical level is the species, with strains, isolates and subtypes folded in**, because
VDJdb folds them (one `InfluenzaA`) and IEDB does not (twelve `Influenza A virus (...)`), and a
cross-source token has to sit at the coarser of the two. Three foldings are judgement calls and
are marked at their entries: dengue serotypes, hepatitis E's two names, and
Candida/Lodderomyces orthopsilosis.

⛔ **McPAS supplies no species at all** and its rows carry `<NA>`. `Pathology` is a disease name,
not an organism, and its `Species` column is the host. Any species-scoped count says what
fraction of its rows came from McPAS and therefore could not be classified.

⚠️ **A value this module has never seen raises**, rather than becoming `<NA>`: a new release
adding a species must be read by a person, because a silent `<NA>` would shrink a species' count
with no sign that anything happened.
"""

from __future__ import annotations

from collections.abc import Mapping

import pandas as pd

#: The canonical token for human self and tumour antigens. ⚠️ Not a pathogen: the largest single
#: value in both sources, and a species survey that leaves it in is mostly measuring it.
HOMO_SAPIENS = "homo_sapiens"

#: Tokens that name no single species -- a genus, a non-biological label, or an unrecorded value.
#: ⛔ Never fold one of these into a species: `HHV` is not evidence for any particular
#: herpesvirus, and a `*_unspecified` token exists so that it cannot quietly become one.
UNRESOLVED = frozenset({
    "adenovirus_unspecified", "bacillus_unspecified", "human_herpesvirus_unspecified",
    "human_papillomavirus_unspecified", "mycobacterium_unspecified", "synthetic", "unknown",
})

#: VDJdb's `antigen.species`, a short controlled vocabulary, to the canonical token.
VDJDB_SPECIES: Mapping[str, str] = {
    "AdV": "adenovirus_unspecified",
    "AlkalihalobacillusTrypoxylicola": "alkalihalobacillus_trypoxylicola",
    "AspergillusOryzae": "aspergillus_oryzae",
    "Bacillus": "bacillus_unspecified",
    "BacillusSubtilis": "bacillus_subtilis",
    "BacillusYapensis": "bacillus_yapensis",
    "CMV": "cytomegalovirus",
    "CandidaOrthopsilosis": "candida_orthopsilosis",
    "CoxsackievirusB": "coxsackievirus_b",
    "CryptococcusNeoformans": "cryptococcus_neoformans",
    "CryptomeriaJaponica": "cryptomeria_japonica",
    "DENV": "dengue_virus",
    "E.Coli": "escherichia_coli",
    "EBV": "epstein_barr_virus",
    "EnterococcusSaccharolyticus": "enterococcus_saccharolyticus",
    "FusariumOxysporum": "fusarium_oxysporum",
    "HAdV2": "human_adenovirus_2",
    "HAdV5": "human_adenovirus_5",
    "HBV": "hepatitis_b_virus",
    "HCV": "hepatitis_c_virus",
    "HCoV-HKU1": "hcov_hku1",
    "HCoV-OC43": "hcov_oc43",
    "HHV": "human_herpesvirus_unspecified",
    "HIV-1": "hiv_1",
    "HPV": "human_papillomavirus_unspecified",
    "HPV16": "hpv_16",
    "HPV18": "hpv_18",
    "HSV-1": "herpes_simplex_1",
    "HSV-2": "herpes_simplex_2",
    "HTLV-1": "htlv_1",
    "HaemophilusInfluenzae": "haemophilus_influenzae",
    "HalalkalibacterHemicellulosilyticus": "halalkalibacter_hemicellulosilyticus",
    "HomoSapiens": HOMO_SAPIENS,
    "InfluenzaA": "influenza_a_virus",
    "InfluenzaB": "influenza_b_virus",
    "KlebsiellaOxytoca": "klebsiella_oxytoca",
    "M.avium": "mycobacterium_avium",
    "M.tuberculosis": "mycobacterium_tuberculosis",
    "MCPyV": "merkel_cell_polyomavirus",
    "MusMusculus": "mus_musculus",
    "OlsenellaUli": "olsenella_uli",
    "PlasmodiumFalciparum": "plasmodium_falciparum",
    "PriestiaKoreensis": "priestia_koreensis",
    "PseudomonasAeruginosa": "pseudomonas_aeruginosa",
    "PseudomonasFluorescens": "pseudomonas_fluorescens",
    "RotavirusA": "rotavirus_a",
    # ⛔ VDJdb's "SARS-CoV" is SARS-CoV-**1**, and it writes the 2019 virus "SARS-CoV-2". IEDB
    # writes them "SARS-CoV1" and "SARS-CoV2". One character apart, opposite meanings.
    "SARS-CoV": "sars_cov_1",
    "SARS-CoV-2": "sars_cov_2",
    "SaccharomycesCerevisiae": "saccharomyces_cerevisiae",
    "SalmonellaTyphi": "salmonella_typhi",
    "SchinkiaAzotoformans": "schinkia_azotoformans",
    "SporosarcinaNewyorkensis": "sporosarcina_newyorkensis",
    "StaphylococcusAureus": "staphylococcus_aureus",
    "StreptomycesKanamyceticus": "streptomyces_kanamyceticus",
    "Synthetic": "synthetic",
    "Unknown": "unknown",
    "VZV": "varicella_zoster_virus",
    "Wheat": "triticum_aestivum",
    "YFV": "yellow_fever_virus",
}

#: IEDB's `antigen.species`, full organism names with strain and host detail appended, to the
#: canonical token. Several values differ only in a strain suffix and fold to one token.
IEDB_SPECIES: Mapping[str, str] = {
    "Acidiphilium cryptum (Acidiphilum cryptum)": "acidiphilium_cryptum",
    "Acinetobacter baylyi": "acinetobacter_baylyi",
    "Agelas mauritiana": "agelas_mauritiana",
    "Akkermansia muciniphila (s__VGWG01 sp945870025)": "akkermansia_muciniphila",
    "Alkalihalobacillus trypoxylicola": "alkalihalobacillus_trypoxylicola",
    "Anoxybacillus flavithermus": "anoxybacillus_flavithermus",
    "Arabidopsis thaliana (mouse-ear cress)": "arabidopsis_thaliana",
    "Arachis hypogaea (peanut)": "arachis_hypogaea",
    "Aspergillus nidulans": "aspergillus_nidulans",
    "Bacillus [genus]": "bacillus_unspecified",
    "Bacillus subtilis": "bacillus_subtilis",
    "Bacillus yapensis": "bacillus_yapensis",
    "Bacteroides fragilis": "bacteroides_fragilis",
    "Bacteroides stercoris": "bacteroides_stercoris",
    "Bat mastadenovirus G": "bat_mastadenovirus_g",
    "Blastococcus saxobsidens DD2 (Blastococcus saxobsidens str. DD2)": "blastococcus_saxobsidens",
    "Borreliella burgdorferi (Lyme disease spirochete)": "borreliella_burgdorferi",
    "Bos taurus (bovine)": "bos_taurus",
    "Cavenderia fasciculata": "cavenderia_fasciculata",
    "Chaerephon bat coronavirus/Kenya/KY22/2006 (Bat coronavirus BtKY22/Chaerephon sp./Kenya/2006)":
        "bat_coronavirus_btky22",
    "Chlamydia trachomatis": "chlamydia_trachomatis",
    'Chlorobium chlorochromatii (epibiont of the phototrophic consortium '
    '\\"Chlorochromatium aggregatum\\")': "chlorobium_chlorochromatii",
    "Corynebacterium glutamicum": "corynebacterium_glutamicum",
    # Coxsackie B serotypes fold, because VDJdb has only the unnumbered "CoxsackievirusB".
    "Coxsackievirus B1 (Coxsackie B virus type 1)": "coxsackievirus_b",
    "Coxsackievirus B4 (Coxsackie B virus type 4)": "coxsackievirus_b",
    # ⚠️ JUDGEMENT CALL: dengue serotypes 1-3 are distinct ICTV species, folded because VDJdb
    # records only "DENV" and a cross-source token must sit at the coarser level.
    "Dengue virus": "dengue_virus",
    "dengue virus type 1 (dengue type 1 D1 virus)": "dengue_virus",
    "dengue virus type 2 (Dengue Virus serotype 2)": "dengue_virus",
    "dengue virus type 3 (Dengue virus serotype 3)": "dengue_virus",
    "Desulfotignum phosphitoxidans DSM 13687": "desulfotignum_phosphitoxidans",
    "Emiliania huxleyi": "emiliania_huxleyi",
    "Encephalitozoon romaleae SJ-2008": "encephalitozoon_romaleae",
    "Enterocloster asparagiformis": "enterocloster_asparagiformis",
    "Enterococcus saccharolyticus": "enterococcus_saccharolyticus",
    "Escherichia coli": "escherichia_coli",
    "H1N1 subtype (H1N1)": "influenza_a_virus",
    "H7N9 subtype (H7N9)": "influenza_a_virus",
    "HIV-1 M:B_ARV2/SF2 (Human immunodeficiency virus type 1 (ARV2/SF2 ISOLATE))": "hiv_1",
    "HIV-1 M:B_HXB2R (Human immunodeficiency virus type 1 (HXB2 ISOLATE))": "hiv_1",
    "HTLV-1 subtype A": "htlv_1",
    "Haemophilus influenzae": "haemophilus_influenzae",
    "Halalkalibacter hemicellulosilyticus": "halalkalibacter_hemicellulosilyticus",
    "Hepatitis B virus (Human hepatitis B virus)": "hepatitis_b_virus",
    "Hepatitis C virus": "hepatitis_c_virus",
    "Hepatitis C virus (isolate BK)": "hepatitis_c_virus",
    "Hepatitis C virus subtype 3a (Hepatitis C virus 3a)": "hepatitis_c_virus",
    # ⚠️ JUDGEMENT CALL: Paslahepevirus balayani is the current name for hepatitis E virus, so the
    # two values are one organism under two nomenclatures and are folded.
    "Hepatitis E virus type 3 (Hepatitis E virus genotype 3)": "hepatitis_e_virus",
    "Paslahepevirus balayani": "hepatitis_e_virus",
    "Homo sapiens (human)": HOMO_SAPIENS,
    "Hordeum vulgare (barley)": "hordeum_vulgare",
    "Human T-cell leukemia virus type I (Human T cell leukemia virus type 1)": "htlv_1",
    "Human adenovirus 2 (Adenovirus 2)": "human_adenovirus_2",
    "Human adenovirus 5 (Adenovirus 5)": "human_adenovirus_5",
    "Human betaherpesvirus 6B (Human herpes virus 6B)": "human_herpesvirus_6b",
    "Human coronavirus 229E (Coronavirus 229E)": "hcov_229e",
    "Human coronavirus HKU1 (CoV-HKU1)": "hcov_hku1",
    "Human coronavirus HKU1 (isolate N1)": "hcov_hku1",
    "Human coronavirus NL63 (Coronavirus NL63)": "hcov_nl63",
    "Human coronavirus OC43 (Human coronavirus (strain OC43))": "hcov_oc43",
    # ⛔ Five different viruses share the prefix "Human herpesvirus ", over seven values. This
    # block is the reason the map is exact. HHV-6B is NOT here: see "Human betaherpesvirus 6B".
    "Human herpesvirus 1": "herpes_simplex_1",
    "Human herpesvirus 2": "herpes_simplex_2",
    "Human herpesvirus 3 (Varicella-zoster virus)": "varicella_zoster_virus",
    "Human herpesvirus 4 (Epstein Barr virus)": "epstein_barr_virus",
    "Human herpesvirus 4 strain B95-8 (Epstein-Barr virus (strain B95-8))": "epstein_barr_virus",
    "Human herpesvirus 5 (Human cytomegalovirus)": "cytomegalovirus",
    "Human herpesvirus 5 strain AD169 (Human cytomegalovirus (strain AD169))": "cytomegalovirus",
    "Human immunodeficiency virus 1 (human immunodeficiency virus 1 HIV-1)": "hiv_1",
    "Human papillomavirus 16 (Human papilloma virus type 16)": "hpv_16",
    "human papillomavirus 18 (Human papilloma virus type 18)": "hpv_18",
    "Human rotavirus A (Human group A rotavirus)": "rotavirus_a",
    "Influenza A virus": "influenza_a_virus",
    "Influenza A virus (A/California/04/2009(H1N1))": "influenza_a_virus",
    "Influenza A virus (A/California/07/2009(H1N1))": "influenza_a_virus",
    "Influenza A virus (A/California/10/1978(H1N1)) (Influenza A virus (A/California/10/78 (H1N1)))":
        "influenza_a_virus",
    "Influenza A virus (A/Canterbury/236/2005(H3N2))": "influenza_a_virus",
    "Influenza A virus (A/England/10/67(H2N2))": "influenza_a_virus",
    "Influenza A virus (A/Oklahoma/309/2006(H3N2)) (Influenza A virus (A/Oklahoma/309/06(H3N2)))":
        "influenza_a_virus",
    "Influenza A virus (A/Otago/5/2005(H1N1))": "influenza_a_virus",
    "Influenza A virus (A/Puerto Rico/8/1934(H1N1)) (Influenza A virus (A/PR 8/34 (H1N1)))":
        "influenza_a_virus",
    "Influenza A virus (A/Wilson-Smith/1933(H1N1)) (Influenza A virus (A/WS/33(H1N1)))":
        "influenza_a_virus",
    "Influenza A virus (A/bar-headed goose/Qinghai/3/2005(H5N1)) "
    "(Influenza A virus (A/bar headed goose/Qinghai/3/2005(H5N1)))": "influenza_a_virus",
    "Influenza A virus (A/chicken/Anhui/1/1998(H9N2)) "
    "(Influenza A virus (A/Chicken/Anhui/1/98(H9N2)))": "influenza_a_virus",
    "Influenza B virus (B/Ann Arbor/1/1986) (Influenza B virus (B/Ann Arbor/1986))":
        "influenza_b_virus",
    "Influenza B virus (B/Brisbane/60/2008)": "influenza_b_virus",
    "Influenza B virus (B/Malaysia/2506/2004)": "influenza_b_virus",
    "Influenza B virus (Influenza virus type B)": "influenza_b_virus",
    "JC polyomavirus (Human polyomavirus (type JC))": "jc_polyomavirus",
    "Kitasatospora setae KM-6054 (Kitasatospora setae str. KM-6054)": "kitasatospora_setae",
    "Legionella longbeachae NSW150 (Legionella longbeachae str. NSW150)": "legionella_longbeachae",
    # ⚠️ JUDGEMENT CALL: Lodderomyces orthopsilosis is the teleomorph of Candida orthopsilosis,
    # which is what VDJdb calls it. One organism, two names, folded onto VDJdb's.
    "Lodderomyces orthopsilosis": "candida_orthopsilosis",
    "Macrophomina phaseolina (charcoal rot)": "macrophomina_phaseolina",
    "Merkel cell polyomavirus (MCPyV isolate R17b)": "merkel_cell_polyomavirus",
    "Middle East respiratory syndrome-related coronavirus (MERS coronavirus)": "mers_cov",
    "Mus musculus (mouse)": "mus_musculus",
    "Mycobacterium": "mycobacterium_unspecified",
    "Mycobacterium avium": "mycobacterium_avium",
    "Mycobacterium tuberculosis": "mycobacterium_tuberculosis",
    "Mycobacterium tuberculosis H37Rv (Mycobacterium tuberculosis str. H37Rv)":
        "mycobacterium_tuberculosis",
    "Myxococcus stipitatus": "myxococcus_stipitatus",
    "NL63-related bat coronavirus": "bat_coronavirus_nl63_related",
    "Ogataea parapolymorpha": "ogataea_parapolymorpha",
    "Olsenella uli": "olsenella_uli",
    "Orthopoxvirus vaccinia (Vaccinia virus)": "vaccinia_virus",
    "Oryctolagus cuniculus (rabbit)": "oryctolagus_cuniculus",
    "Oryzias latipes (Japanese rice fish)": "oryzias_latipes",
    "Pangolin coronavirus": "pangolin_coronavirus",
    "Plasmodium falciparum 3D7": "plasmodium_falciparum",
    "Plasmodium falciparum NF54": "plasmodium_falciparum",
    "Prescottella equi (Rhodococcus (subgen. Prescottella) equi)": "prescottella_equi",
    "Priestia koreensis": "priestia_koreensis",
    "Pseudomonas aeruginosa": "pseudomonas_aeruginosa",
    "Pseudomonas fluorescens": "pseudomonas_fluorescens",
    "Pyrobaculum islandicum": "pyrobaculum_islandicum",
    "Rhizobium leguminosarum": "rhizobium_leguminosarum",
    "Rhodococcus sp. AW25M09": "rhodococcus_sp",
    "Rhodopirellula baltica SH 1": "rhodopirellula_baltica",
    "Ruminiclostridium papyrosolvens": "ruminiclostridium_papyrosolvens",
    "Runella slithyformis": "runella_slithyformis",
    # ⛔ SARS-CoV-1 and SARS-CoV-2 under five spellings between them; see the module docstring.
    "SARS coronavirus BJ01": "sars_cov_1",
    "SARS coronavirus Tor2 (Severe acute respiratory syndrome-related coronavirus Tor2)":
        "sars_cov_1",
    "SARS coronavirus Urbani (SARS coronavirus strain Urbani)": "sars_cov_1",
    "SARS-CoV1": "sars_cov_1",
    "SARS-CoV2": "sars_cov_2",
    "SARS-CoV2 Omicron": "sars_cov_2",
    "Severe acute respiratory syndrome coronavirus 2 Denmark/MinkCluster5/2020": "sars_cov_2",
    "Severe acute respiratory syndrome coronavirus 2 USA/MD-HP20874-PIDUYWZOWA/2021": "sars_cov_2",
    "Severe acute respiratory syndrome coronavirus 2 Wuhan/Hu-1/2019": "sars_cov_2",
    "Saccharomyces cerevisiae (baker's yeast)": "saccharomyces_cerevisiae",
    "Salmonella enterica subsp. enterica serovar Typhi": "salmonella_typhi",
    "Salmonella enterica subsp. enterica serovar Typhimurium": "salmonella_typhimurium",
    "Schinkia azotoformans (Bacillus azotiformans)": "schinkia_azotoformans",
    "Selaginella moellendorffii": "selaginella_moellendorffii",
    "Shigella dysenteriae serotype 1": "shigella_dysenteriae",
    "Shouchella clausii KSM-K16": "shouchella_clausii",
    "Sporosarcina newyorkensis": "sporosarcina_newyorkensis",
    "Staphylococcus aureus": "staphylococcus_aureus",
    "Sulfurovum sp. NBC37-1": "sulfurovum_sp",
    "Thermochaetoides thermophila": "thermochaetoides_thermophila",
    "Trichosporon asahii var. asahii CBS 2479": "trichosporon_asahii",
    "Triticum aestivum (Canadian hard winter wheat)": "triticum_aestivum",
    "Volvox carteri f. nagariensis": "volvox_carteri",
    "Yellow fever virus (Flavivirus febricis)": "yellow_fever_virus",
}

#: Which map applies to a row, by its `database` value. ⛔ McPAS is absent on purpose: it has no
#: species column, so its rows are `<NA>` rather than guessed from `Pathology`.
SOURCE_SPECIES_MAPS: Mapping[str, Mapping[str, str]] = {
    "vdjdb": VDJDB_SPECIES,
    "iedb": IEDB_SPECIES,
}


def canonical_species(values: pd.Series, source: str) -> pd.Series:
    """Map one source's `antigen.species` values onto canonical tokens.

    Args:
        values: that source's raw `antigen.species` column.
        source: "vdjdb" or "iedb". Any other source yields all-`<NA>`, which is what McPAS gets.

    Returns:
        A string Series of canonical tokens, `<NA>` where the input was null.

    Raises:
        KeyError: if a non-null value is not in the source's map. ⚠️ Deliberate: a new release
            adding a species must be read by a person, because mapping it to `<NA>` would shrink
            some species' count with nothing to show that it had happened.
    """
    text = values.astype("string")
    mapping = SOURCE_SPECIES_MAPS.get(source)
    if mapping is None:
        return pd.Series(pd.NA, index=values.index, dtype="string")
    unmapped = sorted(set(text.dropna().unique()) - set(mapping))
    if unmapped:
        raise KeyError(
            f"{len(unmapped)} {source} antigen.species value(s) are not in "
            f"{source.upper()}_SPECIES and must be mapped by hand: {unmapped[:10]}"
        )
    return text.map(mapping).astype("string")


def canonical_species_by_source(pdf: pd.DataFrame, *, source_col: str = "database",
                                species_col: str = "antigen.species") -> pd.Series:
    """Map a multi-source table's species column, each source through its own map.

    Args:
        pdf: a table carrying a raw species column and a column naming each row's database.
        source_col: the column holding the database name.
        species_col: the raw species column.

    Returns:
        Canonical tokens aligned to `pdf.index`, `<NA>` for sources with no species (McPAS).
    """
    out = pd.Series(pd.NA, index=pdf.index, dtype="string")
    for source, block in pdf.groupby(source_col, observed=True):
        out.loc[block.index] = canonical_species(block[species_col], str(source))
    return out

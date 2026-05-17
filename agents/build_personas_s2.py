#!/usr/bin/env python3
"""
build_personas_s2.py
Milestone 5 — Taiwan Study 2 Persona Construction

Convert each Wu 2024 survey respondent's responses into a structured
Traditional Chinese first-person persona ready for agent twin injection.

Source: src/agent/survey-data/selected-repspondents.csv  (N=1,140)
Logic:  Python port of src/agent/code/functions.R + survey-tranformation.R
Output: phase2/agents/taiwan_personas.csv
          columns: respondent_id, experiment_group, persona_text

Variable mapping (8 sections):
  Part 1: Basic demographics — v39(birth yr), v49(gender), v43(edu),
          v48(income), v40(county), v42(ethnicity), v46(party), v47(strength),
          v34(political interest), v35(Tsai approval), v8(vote), v13(vote likelihood),
          v29(media attention)
  Part 2: Candidate ratings — v24s1/v24s2/v24s3 (Lai/Ko/Hou, 0-10)
  Part 3: National identity — v36(Taiwan pride), v38(independence stance), v41(identity)
  Part 4: War perception — v4s4(China attack 10-20yr), v4s5(5-10yr), v32(US aid)
  Part 5: US-China relations — v30(US impression), v31(China impression), v33(resistance)
  Part 6: US-China power — v16/v17(military), v18/v19(economic)
  Part 7: International stance — v20(US stability), v21(China threat/opp), v22(lean)
  Part 8: Economic assessment — v25/v27(current), v26/v28(future)
"""

import os
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE       = Path(__file__).parent
ROOT       = BASE.parent
SRC_DATA   = ROOT.parent / 'src' / 'agent' / 'survey-data' / 'selected-repspondents.csv'
OUT_PATH   = BASE / 'taiwan_personas.csv'

# ---------------------------------------------------------------------------
# Missing / special-value sentinels (numeric codes used in raw data)
# ---------------------------------------------------------------------------
MISSING_CODES = {96, 97, 98, 99}
MISSING_STRS  = {'跳答', '遺漏值', '不知道', '拒答', '其他', 'NA', 'nan'}


def is_missing(val):
    """True if val represents a missing/refused/skip response."""
    if val is None:
        return True
    s = str(val).strip()
    if s in MISSING_STRS or s == '':
        return True
    try:
        return int(float(s)) in MISSING_CODES
    except (ValueError, TypeError):
        return False


# ---------------------------------------------------------------------------
# Factor-label decoders
# (mirrors the factor() calls in survey-tranformation.R)
# The CSV may contain either numeric codes or already-factored label strings.
# These functions normalise both forms.
# ---------------------------------------------------------------------------

GENDER_MAP = {1: '男性', 2: '女性', 3: '其他'}
EDU_MAP    = {1: '識字但未入學', 2: '小學', 3: '初/國中', 4: '高中職',
              5: '專科', 6: '技術學院/大學', 7: '研究所（碩博士）'}
INCOME_MAP = {1: '19,999 元及以下', 2: '20,000 元至 29,999 元',
              3: '30,000 元至 49,999 元', 4: '50,000 元至 69,999 元',
              5: '70,000 元至 89,999 元', 6: '90,000 元至 109,999 元',
              7: '110,000 元至 129,999 元', 8: '130,000 元至 149,999 元',
              9: '150,000 元及以上'}
COUNTY_MAP = {1: '基隆市', 2: '台北市', 3: '新北市', 4: '桃園市',
              5: '新竹市', 6: '新竹縣', 7: '苗栗縣', 8: '台中市',
              9: '彰化縣', 10: '嘉義市', 11: '南投縣', 12: '雲林縣',
              13: '嘉義縣', 14: '台南市', 15: '高雄市', 16: '屏東縣',
              17: '台東縣', 18: '花蓮縣', 19: '宜蘭縣', 20: '澎湖縣',
              21: '金門縣', 22: '連江縣', 23: '其他'}
ETHNICITY_MAP = {1: '本省客家人', 2: '本省閩南人', 3: '中國各省市人',
                 4: '原住民', 5: '其他'}
PARTY_MAP  = {1: '民進黨', 2: '國民黨', 3: '臺灣民眾黨', 4: '時代力量',
              5: '臺灣基進黨', 6: '新黨', 7: '綠黨', 8: '親民黨',
              9: '社會民主黨', 10: '統促黨', 14: '其他'}
STRENGTH_MAP = {1: '很強', 2: '普通', 3: '一點點', 4: '看情形'}
POL_INT_MAP  = {1: '非常不感興趣', 2: '有點不感興趣',
                3: '有點感興趣', 4: '非常感興趣'}
TSAI_MAP     = {1: '非常不滿意', 2: '不滿意', 3: '滿意', 4: '非常滿意'}
VOTE_MAP     = {1: '賴清德', 2: '柯文哲', 3: '侯友宜', 4: '郭台銘', 5: '其他'}
VOTE_LIKE_MAP = {1: '一定不會', 2: '不會', 3: '可能會', 4: '一定會'}
MEDIA_MAP    = {1: '一點都不注意', 2: '不太注意',
                3: '有點注意', 4: '非常注意'}
PRIDE_MAP    = {1: '非常不光榮', 2: '不光榮', 3: '光榮', 4: '非常光榮'}
INDEP_MAP    = {1: '臺灣應該儘快獨立',
                2: '先維持現狀，以後再走向獨立',
                3: '先維持現狀，以後再看情形',
                4: '先維持現狀，以後再和中國統一',
                5: '永遠維持現狀',
                6: '臺灣應該儘快和中國統一',
                7: '其他'}
IDENTITY_MAP = {1: '臺灣人', 2: '兩者都是', 3: '中國人', 4: '其他'}
ATTACK_MAP   = {1: '非常不可能', 2: '不可能',
                3: '可能', 4: '非常可能', 5: '其他'}
RESIST_MAP   = {1: '一定不會', 2: '不會', 3: '可能會也可能不會',
                4: '會', 5: '一定會', 6: '其他'}
IMPR_MAP     = {1: '非常不好', 2: '不好', 3: '好', 4: '非常好'}
POWER_MAP    = {1: '美國強很多', 2: '美國強一些', 3: '一樣強',
                4: '中國強一些', 5: '中國強很多'}
ECON_CURR_MAP = {1: '非常不好', 2: '比較不好', 3: '差不多',
                 4: '比較好', 5: '非常好'}
ECON_FUTR_MAP = {1: '會變非常不好', 2: '會變不好', 3: '差不多',
                 4: '會變好', 5: '會變非常好'}


def decode(val, mapping):
    """Return the label for val using mapping; return '' if missing."""
    if is_missing(val):
        return ''
    # Try as string label first (already factored)
    s = str(val).strip()
    for v, label in mapping.items():
        if s == label:
            return label
    # Try numeric
    try:
        k = int(float(s))
        return mapping.get(k, '')
    except (ValueError, TypeError):
        return ''


def decode_0to10(val):
    """
    Normalise a 0–10 scale variable.
    The CSV may contain plain integers ('2', '8') or factored labels
    ('0-完全不穩定', '5-中立', '5-兩國等距', '10-完全靠向美國', etc.).
    Returns int 0–10 or None if missing.
    """
    if is_missing(val):
        return None
    s = str(val).strip()
    if s in ('跳答', '遺漏值'):
        return None
    # Extract leading integer from labels like '0-完全不穩定' or '5-兩國等距'
    try:
        return int(float(s.split('-')[0]))
    except (ValueError, IndexError):
        return None


# ---------------------------------------------------------------------------
# Text-generation helpers (mirror functions.R)
# ---------------------------------------------------------------------------

def birth_year_text(v39):
    """'民國XX年出生的'."""
    if is_missing(v39):
        return ''
    try:
        return f'民國{int(float(str(v39)))}年出生的'
    except (ValueError, TypeError):
        return ''


def rating_text(score, candidate_name):
    """Candidate feeling thermometer (0-10)."""
    if is_missing(score):
        return f'我未對{candidate_name}表達評價'
    try:
        s = int(float(str(score)))
        return f'我對{candidate_name}的評分為{s}分'
    except (ValueError, TypeError):
        return f'我未對{candidate_name}表達評價'


def v36_text(val):
    """Pride at being Taiwanese."""
    s = decode(val, PRIDE_MAP)
    return s if s else '未表達感受'


def v41_text(val):
    """National identity."""
    s = decode(val, IDENTITY_MAP)
    return s if s else '未表明身份認同'


def v38_text(val):
    """Independence/unification stance."""
    if is_missing(val):
        return 'NA'
    s = str(val).strip()
    # If already a label string
    for label in INDEP_MAP.values():
        if s == label:
            return s
    # Numeric
    try:
        return INDEP_MAP.get(int(float(s)), 'NA')
    except (ValueError, TypeError):
        return 'NA'


def attack_risk_text(val):
    """China attack probability text block."""
    if is_missing(val):
        return '無法評估'
    s = decode(val, ATTACK_MAP)
    if not s or s == '其他':
        return '無法評估'
    return f'認為中國{s}會以武力攻打臺灣'


def us_aid_text(val):
    """US military aid likelihood."""
    # Uses v32 (personal resistance willingness as proxy for US aid? No — actually
    # looking at the R code: handle_response(dataframe$v32[i]) is used for
    # "我認為美國 __ 直接派兵援助臺灣" — this maps resistance codes to aid likelihood.)
    # The R handle_response returns the raw factor label directly for valid responses.
    # For v32: 1=一定不會, 2=不會, 3=可能會也可能不會, 4=會, 5=一定會
    if is_missing(val):
        return '無法確定是否會'
    s = decode(val, RESIST_MAP)
    if not s or s == '其他':
        return '無法確定是否會'
    return s


def impression_text(val, map_=None):
    """US or China overall impression."""
    if map_ is None:
        map_ = IMPR_MAP
    if is_missing(val):
        return '無明確評價'
    s = decode(val, map_)
    return s if s else '無明確評價'


def resistance_group_text(val):
    """Would Taiwanese people resist? (v33)"""
    valid = {'一定不會', '不會', '可能會也可能不會', '會', '一定會'}
    if is_missing(val):
        return '我不知道我們台灣人會不會去抵抗'
    s = decode(val, RESIST_MAP)
    if s in valid:
        return f'我認為我們台灣人{s}抵抗'
    return '我不知道我們台灣人會不會去抵抗'


def power_text(val):
    """US-China power comparison."""
    if is_missing(val):
        return '我無法評估'
    s = decode(val, POWER_MAP)
    return s if s else '我無法評估'


def v20_text(val):
    """US stabilising effect on Taiwan Strait (0-10)."""
    n = decode_0to10(val)
    if n is None:
        return '對此問題我選擇不表態。'
    return f'在這個量表上，我給予 {n} 分。'


def v21_text(val):
    """China opportunity vs threat (0-10)."""
    n = decode_0to10(val)
    if n is None:
        return '對這個議題我選擇不表態。'
    return f'以0到10分評估（0分代表威脅，10分代表機會），我給予 {n} 分。'


def v22_text(val):
    """Taiwan lean US vs China (0-10)."""
    n = decode_0to10(val)
    if n is None:
        return '我選擇不表明立場。'
    if n == 5:
        lean = '因此我認為台灣應該保持中立，與兩國等距。'
    elif n < 5:
        lean = '因此我較傾向認為台灣應該靠向中國。'
    else:
        lean = '因此我較傾向認為台灣應該靠向美國。'
    return f'以0到10分評估（0分代表應靠向中國，10分代表應靠向美國），我給予 {n} 分，{lean}'


def econ_curr_text(val):
    """Current economic evaluation."""
    if is_missing(val):
        return 'NA'
    s = decode(val, ECON_CURR_MAP)
    return s if s else 'NA'


def econ_futr_text(val):
    """Future economic evaluation."""
    if is_missing(val):
        return 'NA'
    s = decode(val, ECON_FUTR_MAP)
    return s if s else 'NA'


# ---------------------------------------------------------------------------
# Main persona generator
# ---------------------------------------------------------------------------

def generate_persona(row):
    """
    Build a Traditional Chinese first-person persona for one survey respondent.
    Mirrors generate_persona() in functions.R.
    Returns a string of the system_message text.
    """

    # ------------------------------------------------------------------
    # Part 1: Basic demographics
    # ------------------------------------------------------------------
    parts1 = []
    by = birth_year_text(row.get('v39'))
    gd = decode(row.get('v49'), GENDER_MAP)
    if by:
        suffix = f'{gd}。' if gd else '。'
        parts1.append(f'{by}{suffix}')

    edu = decode(row.get('v43'), EDU_MAP)
    if edu:
        parts1.append(f'我擁有{edu}學歷。')

    inc = decode(row.get('v48'), INCOME_MAP)
    if inc:
        parts1.append(f'我總家庭收入落在{inc}之間。')

    cty = decode(row.get('v40'), COUNTY_MAP)
    if cty:
        parts1.append(f'目前戶籍在{cty}。')

    eth = decode(row.get('v42'), ETHNICITY_MAP)
    if eth:
        parts1.append(f'我父親是{eth}。')

    pty = decode(row.get('v46'), PARTY_MAP)
    if pty:
        parts1.append(f'我支持{pty}政黨。')

    str_ = decode(row.get('v47'), STRENGTH_MAP)
    if str_:
        parts1.append(f'對這個政黨的支持強度是{str_}。')

    pi = decode(row.get('v34'), POL_INT_MAP)
    if pi:
        parts1.append(f'整體來說，我對政治的事情{pi}。')

    tsai = decode(row.get('v35'), TSAI_MAP)
    if tsai:
        parts1.append(f'我對蔡英文政府的整體表現{tsai}。')

    vote = decode(row.get('v8'), VOTE_MAP)
    if vote:
        parts1.append(f'如果明天就要投票選總統，我會投給{vote}。')

    vl = decode(row.get('v13'), VOTE_LIKE_MAP)
    if vl:
        parts1.append(f'如果明天就要投票選舉總統和立法委員，我{vl}去投票。')

    med = decode(row.get('v29'), MEDIA_MAP)
    if med:
        parts1.append(f'我平常{med}媒體對「美中臺關係」的新聞報導。')

    basic_info = ''.join(parts1)

    # ------------------------------------------------------------------
    # Part 2: Candidate ratings
    # ------------------------------------------------------------------
    cand_text = (
        '四位總統候選人中，以0表示「非常不喜歡」，5表示「普通沒感覺」，10表示「非常喜歡」。'
        + rating_text(row.get('v24s1'), '民進黨提名總統候選人賴清德') + '。'
        + rating_text(row.get('v24s2'), '總統候選人柯文哲') + '。'
        + rating_text(row.get('v24s3'), '國民黨總統候選人侯友宜') + '。'
    )

    # ------------------------------------------------------------------
    # Part 3: National identity and independence stance
    # ------------------------------------------------------------------
    identity_text = (
        f'我對身為臺灣人感到{v36_text(row.get("v36"))}。'
        f'對於台灣未來的統獨問題，我較傾向於{v38_text(row.get("v38"))}。'
        f'當被問到自己的身份認同時，我認為自己是{v41_text(row.get("v41"))}。'
    )

    # ------------------------------------------------------------------
    # Part 4: War perception and US role
    # ------------------------------------------------------------------
    war_text = (
        f'有關中國是否會攻打台灣，對於未來10到20年的情況，我{attack_risk_text(row.get("v4s4"))}；'
        f'而對於未來5到10年的情況，我{attack_risk_text(row.get("v4s5"))}。'
        f'我認為美國{us_aid_text(row.get("v32"))}直接派兵援助臺灣。'
    )

    # ------------------------------------------------------------------
    # Part 5: US-China relations and resistance willingness
    # ------------------------------------------------------------------
    us_china_text = (
        f'我對美國的整體印象{impression_text(row.get("v30"))}，'
        f'對中國的整體印象{impression_text(row.get("v31"))}。'
        f'如果臺灣與中國發生戰爭，{resistance_group_text(row.get("v33"))}。'
    )

    # ------------------------------------------------------------------
    # Part 6: US-China power comparison
    # ------------------------------------------------------------------
    power_text_block = (
        f'在軍事競賽上，我認為目前美國與中國的軍事力量{power_text(row.get("v16"))}；'
        f'而20年後，我認為美國與中國的軍事力量則{power_text(row.get("v17"))}。'
        f'在經濟影響力方面，我認為目前美國與中國的經濟影響力{power_text(row.get("v18"))}；'
        f'而20年後，我認為美國與中國的經濟影響力則{power_text(row.get("v19"))}。'
    )

    # ------------------------------------------------------------------
    # Part 7: International stance
    # ------------------------------------------------------------------
    intl_text = (
        '關於美國對台海的影響，我的看法是：0分代表美國造成臺海不穩定，10分則代表美國促進臺海穩定。'
        + v20_text(row.get('v20'))
        + '至於中國對臺灣的影響，有人認為中國是臺灣貿易與經濟成長的機會，'
          '也有人視中國為臺灣國家安全與民主自由的威脅。'
        + v21_text(row.get('v21'))
        + '在台灣應該靠向美國或中國的問題上，'
        + v22_text(row.get('v22'))
    )

    # ------------------------------------------------------------------
    # Part 8: Economic assessment
    # ------------------------------------------------------------------
    econ_text = (
        f'我認為台灣現在的經濟狀況比1年以前{econ_curr_text(row.get("v25"))}。'
        f'我覺得自己目前的經濟狀況比1年以前{econ_curr_text(row.get("v27"))}。'
        f'對於台灣未來1年的經濟狀況，我認為{econ_futr_text(row.get("v26"))}。'
        f'對於自己未來1年的經濟狀況，我認為{econ_futr_text(row.get("v28"))}。'
    )

    # ------------------------------------------------------------------
    # Assemble full persona
    # ------------------------------------------------------------------
    persona = (
        '在台灣2024年總統選舉中，你扮演以下選民角色：\n'
        '【基本資料】\n'
        + basic_info + '\n'
        '【政治立場】\n'
        + cand_text + '\n'
        '【國家認同】\n'
        + identity_text + '\n'
        '【兩岸與國際關係觀點】\n'
        + war_text + '\n'
        '  • 美中關係看法\n'
        + us_china_text + '\n'
        '  • 美中實力比較\n'
        + power_text_block + '\n'
        '  • 國際立場\n'
        + intl_text + '\n'
        '【經濟評價】\n'
        + econ_text
    )

    return persona


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print(f'Reading survey data: {SRC_DATA}')
    df = pd.read_csv(SRC_DATA, low_memory=False)
    print(f'  Rows: {len(df)}  Columns: {len(df.columns)}')
    print(f'  Control: {(df.experiment_group == "Control").sum()}  '
          f'Treatment: {(df.experiment_group == "Treatment").sum()}')

    records = []
    for _, row in df.iterrows():
        pid      = str(row['id'])
        grp      = str(row['experiment_group'])
        persona  = generate_persona(row)
        records.append({
            'respondent_id':    pid,
            'experiment_group': grp,
            'persona_text':     persona,
        })

    out = pd.DataFrame(records)
    out.to_csv(OUT_PATH, index=False)
    print(f'\nPersonas written → {OUT_PATH}')
    print(f'  Total: {len(out)}  Control: {(out.experiment_group=="Control").sum()}  '
          f'Treatment: {(out.experiment_group=="Treatment").sum()}')

    # Quick spot-check: print persona for first Treatment agent
    sample = out[out.experiment_group == 'Treatment'].iloc[0]
    print(f'\n--- Sample persona (id={sample.respondent_id}, {sample.experiment_group}) ---')
    print(sample.persona_text[:600])
    print('...')


if __name__ == '__main__':
    main()

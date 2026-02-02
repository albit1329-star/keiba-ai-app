import streamlit as st
import pandas as pd
import numpy as np
import requests
import io
import joblib
import os
import re
import altair as alt
from datetime import datetime

# ==========================================
# 0. アプリ設定
# ==========================================
st.set_page_config(page_title="Ultimate AI Forecast v4", layout="wide")

MODEL_PATH = 'keiba_model.pkl'
ENCODER_PATH = 'jockey_encoder.pkl'
HISTORY_FILE = 'bet_history.csv'
FEATURES = ['枠番', '馬番', '斤量', '単勝', '人気', '体重', '体重増減', '年齢', '競馬場', '騎手コード']

# ==========================================
# 1. バックエンド関数
# ==========================================
@st.cache_resource
def load_resources():
    resources = {}
    if os.path.exists(MODEL_PATH):
        try: resources['model'] = joblib.load(MODEL_PATH)
        except: return None
    else: return None

    if os.path.exists(ENCODER_PATH):
        try: resources['encoder'] = joblib.load(ENCODER_PATH)
        except: resources['encoder'] = None
    else: resources['encoder'] = None
    return resources

def get_race_data_robust(race_id):
    url = f"https://race.netkeiba.com/race/shutuba.html?race_id={race_id}"
    headers = {"User-Agent": "Mozilla/5.0"}
    try:
        response = requests.get(url, headers=headers, timeout=10)
        response.encoding = 'EUC-JP'
        dfs = pd.read_html(io.StringIO(response.text))
    except: return pd.DataFrame()

    target_df = None
    for df in dfs:
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = ['_'.join(map(str, col)).strip() for col in df.columns.values]
        else:
            df.columns = [str(col).strip() for col in df.columns]
        df.columns = df.columns.str.replace(' ', '')
        if any('馬名' in col for col in df.columns):
            target_df = df
            break

    if target_df is None: return pd.DataFrame()
    rows = len(target_df)
    
    def safe_extract(keywords, fallback_idx, dtype='str'):
        for col in target_df.columns:
            if any(k in col for k in keywords):
                data = target_df[col]
                if dtype == 'int': return pd.to_numeric(data, errors='coerce').fillna(0).astype(int)
                if dtype == 'float': return pd.to_numeric(data, errors='coerce').fillna(57.0)
                return data.astype(str).str.strip()
        try:
            data = target_df.iloc[:, fallback_idx]
            if dtype == 'int': return pd.to_numeric(data, errors='coerce').fillna(0).astype(int)
            if dtype == 'float': return pd.to_numeric(data, errors='coerce').fillna(57.0)
            return data.astype(str).str.strip()
        except: return pd.Series(['']*rows)

    df_out = pd.DataFrame()
    df_out['枠番'] = safe_extract(['枠番', '枠'], 0, 'int')
    df_out['馬番'] = safe_extract(['馬番', 'No'], 1, 'int')
    raw_names = safe_extract(['馬名', '競走馬'], 3, 'str')
    df_out['馬名'] = raw_names.str.replace(r'\d+', '', regex=True).str.replace(r'\n.*', '', regex=True).str.strip()
    df_out['騎手'] = safe_extract(['騎手'], 6, 'str')
    df_out['斤量'] = safe_extract(['斤量'], 5, 'float')
    
    raw_age_sex = safe_extract(['性齢'], 4, 'str')
    df_out['性齢'] = raw_age_sex
    ages = []
    for val in raw_age_sex:
        match = re.search(r'\d+', str(val))
        ages.append(int(match.group()) if match else 5)
    df_out['年齢'] = ages

    raw_weight = safe_extract(['馬体重', '体重'], 8, 'str')
    weights, diffs = [], []
    for val in raw_weight:
        match = re.search(r'(\d+)\(([-+]?\d+)\)', str(val))
        if match:
            weights.append(int(match.group(1)))
            diffs.append(int(match.group(2)))
        elif str(val).isdigit():
            weights.append(int(val)); diffs.append(0)
        else:
            weights.append(480); diffs.append(0)
    df_out['体重'] = weights
    df_out['体重増減'] = diffs
    if df_out['馬番'].sum() == 0: df_out['馬番'] = range(1, rows + 1)
    df_out['単勝'] = 0.0
    return df_out

# ==========================================
# 2. AI分析ロジック
# ==========================================
def run_ai_analysis(df, race_id, base_unit, resources, threshold_ev):
    model = resources.get('model')
    encoder = resources.get('encoder')
    if df.empty or model is None: return pd.DataFrame()

    df['人気'] = df['単勝'].replace(0, 100).rank(method='min').astype(int)
    try: place_code = int(str(race_id)[4:6])
    except: place_code = 5
    df['競馬場'] = place_code

    if encoder:
        jockey_map = dict(zip(encoder.classes_, encoder.transform(encoder.classes_)))
        df['騎手コード'] = df['騎手'].map(jockey_map).fillna(0).astype(int)
    else: df['騎手コード'] = 0
    
    X_live = df[FEATURES].fillna(0)
    
    try:
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(X_live)
            df['ai_prob'] = probs[:, 1] * 100 
        else:
            df['ai_prob'] = model.predict(X_live) * 100
    except: df['ai_prob'] = 0

    safe_odds = df['単勝'].replace(0, 100.0) 
    df['odds_prob'] = (80 / safe_odds)
    
    df['final_prob'] = (df['ai_prob'] * 0.75) + (df['odds_prob'] * 0.25)
    df['expected_value'] = (df['final_prob'] / 100) * df['単勝']

    def calculate_bet(row):
        ev = row['expected_value']
        prob = row['final_prob']
        if ev >= threshold_ev and prob >= 5.0:
            strength = min((ev - threshold_ev + 0.5) * 2.0, 5.0)
            return max(int(base_unit * strength // 100 * 100), 500)
        return 0

    df['投資総額'] = df.apply(calculate_bet, axis=1)
    df['判定'] = df['投資総額'].apply(lambda x: "🔥 勝負" if x >= base_unit*2.0 else ("👀 推奨" if x > 0 else "ー"))
    
    return df.sort_values('expected_value', ascending=False)

# ==========================================
# 3. 履歴管理ロジック
# ==========================================
def load_history():
    if os.path.exists(HISTORY_FILE):
        return pd.read_csv(HISTORY_FILE)
    return pd.DataFrame(columns=['日時', 'レースID', '馬名', '賭式', '投資額', 'オッズ', '結果', '払戻金'])

def save_bet(race_id, row, bet_amount):
    history = load_history()
    new_record = pd.DataFrame({
        '日時': [datetime.now().strftime("%Y-%m-%d %H:%M")],
        'レースID': [race_id],
        '馬名': [row['馬名']],
        '賭式': ['単勝'], # 簡易的に単勝のみ
        '投資額': [bet_amount],
        'オッズ': [row['単勝']],
        '結果': ['未'],
        '払戻金': [0]
    })
    history = pd.concat([history, new_record], ignore_index=True)
    history.to_csv(HISTORY_FILE, index=False)

def update_result(index, result_status):
    history = load_history()
    if index < len(history):
        row = history.iloc[index]
        bet = row['投資額']
        odds = row['オッズ']
        
        if result_status == '的中':
            return_amount = int(bet * odds)
            history.at[index, '結果'] = '的中'
            history.at[index, '払戻金'] = return_amount
        else:
            history.at[index, '結果'] = 'ハズレ'
            history.at[index, '払戻金'] = 0
            
        history.to_csv(HISTORY_FILE, index=False)

# ==========================================
# 4. メインUI
# ==========================================
def main():
    st.sidebar.title("🏇 Ultimate AI v4")
    page = st.sidebar.radio("メニュー", ["🤖 レース予想", "💰 収支管理"])
    
    resources = load_resources()
    if resources is None: st.stop()

    # --- ページ1: レース予想 ---
    if page == "🤖 レース予想":
        st.title("📈 AI予想モード")
        
        with st.sidebar:
            st.markdown("---")
            threshold_ev = st.slider("期待値ボーダー", 0.5, 3.0, 1.3, 0.1)
            monthly_budget = st.number_input("月間予算", value=50000, step=5000)
            base_unit = monthly_budget // 20
            st.info(f"基準額: ¥{base_unit:,}")
            
            race_id = st.text_input("レースID", value="202501010101")
            if st.button("データ取得 📥"):
                with st.spinner("取得中..."):
                    raw = get_race_data_robust(race_id)
                    if not raw.empty:
                        st.session_state.raw_data = raw
                        st.success("完了")
                    else: st.error("失敗")

        if 'raw_data' in st.session_state:
            df = st.session_state.raw_data
            
            # 入力フォーム（枠番、斤量含む）
            edited_df = st.data_editor(
                df[['枠番','馬番','馬名','騎手','斤量','単勝','体重','体重増減','性齢']],
                column_config={
                    "枠番": st.column_config.NumberColumn(format="%d", width="small"),
                    "馬番": st.column_config.NumberColumn(format="%d", width="small"),
                    "単勝": st.column_config.NumberColumn(format="%.1f", step=0.1),
                    "斤量": st.column_config.NumberColumn(format="%.1f", disabled=True),
                },
                hide_index=True, use_container_width=True
            )
            
            if st.button("⚡ 分析実行", type="primary"):
                calc_df = edited_df.copy()
                if '年齢' not in calc_df.columns:
                     calc_df['年齢'] = calc_df['性齢'].apply(lambda x: int(re.search(r'\d+', str(x)).group()) if re.search(r'\d+', str(x)) else 5)
                res = run_ai_analysis(calc_df, race_id, base_unit, resources, threshold_ev)
                st.session_state.result_df = res

            if 'result_df' in st.session_state:
                res = st.session_state.result_df
                st.divider()
                
                # グラフ
                chart = alt.Chart(res).mark_circle(size=200).encode(
                    x=alt.X('単勝', scale=alt.Scale(type='log', domain=[1, 200])),
                    y=alt.Y('final_prob', title='勝率(%)'),
                    color=alt.Color('判定', scale=alt.Scale(domain=['🔥 勝負', '👀 推奨', 'ー'], range=['red', 'orange', 'gray'])),
                    tooltip=['馬名', '単勝', 'final_prob', 'expected_value']
                ).interactive()
                st.altair_chart(chart, use_container_width=True)

                # 推奨馬リスト
                targets = res[res['投資総額'] > 0]
                if not targets.empty:
                    st.subheader("🎯 推奨馬（購入記録ボタン付き）")
                    for _, row in targets.iterrows():
                        col1, col2 = st.columns([3, 1])
                        with col1:
                            st.info(f"**{row['馬名']}** (枠{row['枠番']}番{row['馬番']})  |  単勝{row['単勝']}倍  |  推奨: ¥{row['投資総額']:,}")
                        with col2:
                            # 記録ボタン（一意なキーが必要）
                            btn_key = f"save_{race_id}_{row['馬番']}"
                            if st.button("💾 記録", key=btn_key):
                                save_bet(race_id, row, row['投資総額'])
                                st.toast(f"{row['馬名']}を記録しました！")
                else:
                    st.warning("推奨馬なし（ケン推奨）")

                st.dataframe(res[['判定','枠番','馬番','馬名','単勝','final_prob','expected_value','投資総額']].style.background_gradient(subset=['expected_value'], cmap='Reds'))

    # --- ページ2: 収支管理 ---
    elif page == "💰 収支管理":
        st.title("💰 収支管理 & 回収率分析")
        history = load_history()
        
        if history.empty:
            st.info("まだ記録がありません。「レース予想」画面で『記録』ボタンを押すとここに追加されます。")
        else:
            # KPI計算
            total_invest = history['投資額'].sum()
            finished_races = history[history['結果'] != '未']
            total_return = finished_races['払戻金'].sum()
            invest_finished = finished_races['投資額'].sum()
            
            roi = (total_return / invest_finished * 100) if invest_finished > 0 else 0
            
            # KPI表示
            kpi1, kpi2, kpi3 = st.columns(3)
            kpi1.metric("現在の回収率", f"{roi:.1f}%", delta=f"{roi-100:.1f}%")
            kpi2.metric("総収支", f"¥{total_return - invest_finished:,}", delta_color="normal")
            kpi3.metric("戦績", f"{len(finished_races)}戦 {len(finished_races[finished_races['結果']=='的中'])}勝")

            st.divider()
            st.subheader("📝 履歴データの更新")
            st.caption("レースが終わったら、結果を「未」から「的中」か「ハズレ」に変更してください。")

            # 編集用テーブル
            for i, row in history.iterrows():
                if row['結果'] == '未':
                    c1, c2, c3, c4 = st.columns([2, 2, 2, 2])
                    c1.write(f"**{row['馬名']}** (¥{row['投資額']})")
                    c2.write(f"{row['日時']}")
                    
                    if c3.button("🎯 的中！", key=f"win_{i}"):
                        update_result(i, '的中')
                        st.rerun()
                    if c4.button("💀 ハズレ", key=f"lose_{i}"):
                        update_result(i, 'ハズレ')
                        st.rerun()
            
            # 完了した履歴の表示
            st.subheader("📜 確定済み履歴")
            st.dataframe(history[history['結果'] != '未'].sort_index(ascending=False), use_container_width=True)

if __name__ == "__main__":
    main()
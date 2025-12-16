import streamlit as st
import os
import numpy as np
from PIL import Image
import plotly.graph_objects as go
import pandas as pd
from plyfile import PlyData
import json

# --- 1. 核心数据处理 ---

def load_index_json(json_path):
    """加载预先生成的索引文件"""
    if not os.path.exists(json_path):
        return []
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        st.error(f"加载索引 JSON 失败: {e}")
        return []

def load_qa_status(json_path):
    """加载已保存的 QA 标记结果"""
    if not os.path.exists(json_path):
        return {}
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except:
        return {}

def save_qa_status(qa_json_path, item_data, is_good):
    """将当前条目的标记保存到结果 JSON 中"""
    if not qa_json_path:
        return

    qa_data = load_qa_status(qa_json_path)
    # 使用索引中的唯一绝对路径作为 Key
    unique_key = item_data["abs_path"]
    
    qa_data[unique_key] = {
        "sub_dir": item_data["sub_dir"],
        "is_good": is_good,
        "abs_path": item_data["abs_path"],
        "files": item_data["files"],
        "qa_date": pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')
    }

    with open(qa_json_path, 'w', encoding='utf-8') as f:
        json.dump(qa_data, f, indent=4, ensure_ascii=False)

# --- 2. 3D & 2D 渲染逻辑 ---

def read_ply_data(file_path):
    if not file_path or not os.path.exists(file_path):
        return None, None, None, None, None, None, None
    try:
        plydata = PlyData.read(file_path)
        vertex = plydata['vertex'].data
        x, y, z = vertex['x'], vertex['y'], vertex['z']
        
        colors = None
        if all(c in vertex.dtype.names for c in ['red', 'green', 'blue']):
            colors = np.vstack([vertex['red'], vertex['green'], vertex['blue']]).T / 255.0
            
        i, j, k = None, None, None
        if 'face' in plydata:
            faces = plydata['face'].data['vertex_indices']
            i = np.array([f[0] for f in faces])
            j = np.array([f[1] for f in faces])
            k = np.array([f[2] for f in faces])
        return x, y, z, colors, i, j, k
    except:
        return None, None, None, None, None, None, None

def visualize_ply_plotly(x, y, z, colors, i, j, k, title):
    if i is not None:
        trace = go.Mesh3d(x=x, y=y, z=z, i=i, j=j, k=k, color='lightgray', 
                          opacity=0.8, lighting=dict(ambient=0.3, diffuse=0.8, specular=0.1))
    else:
        trace = go.Scatter3d(x=x, y=y, z=z, mode='markers', marker=dict(size=1.2, color='lightblue'))
    
    fig = go.Figure(data=[trace])
    fig.update_layout(title=title, height=450, margin=dict(l=0, r=0, b=0, t=30),
                      scene=dict(xaxis=dict(visible=False), yaxis=dict(visible=False), 
                                 zaxis=dict(visible=False), aspectmode='data'))
    return fig

# --- 3. 页面部分 ---

def display_main_view(item):
    """左侧可视化区域"""
    st.title(f"📂 样本: `{item['sub_dir']}`")
    st.caption(f"路径: {item['abs_path']}")
    
    files = item.get("files", {})

    # # --- 3D 显示区 ---
    # st.subheader("3D 点云/网格")
    # ply_keys = [k for k in files.keys() if k.endswith('.ply') or k == 'base_ply']
    # if ply_keys:
    #     cols = st.columns(len(ply_keys))
    #     for idx, key in enumerate(ply_keys):
    #         with cols[idx]:
    #             path = files[key]
    #             x, y, z, c, i, j, k = read_ply_data(path)
    #             if x is not None:
    #                 st.plotly_chart(visualize_ply_plotly(x, y, z, c, i, j, k, key), use_container_width=True)
    #             else:
    #                 st.warning(f"无法解析: {key}")
    # else:
    #     st.info("未在 JSON 中找到 PLY 文件路径")

    # st.divider()

    # --- 2D 显示区 ---
    st.subheader("2D 图像")
    png_keys = [k for k in files.keys() if k.endswith('.png')]
    if png_keys:
        cols_img = st.columns(len(png_keys))
        for idx, key in enumerate(png_keys):
            with cols_img[idx]:
                path = files[key]
                if os.path.exists(path):
                    st.image(Image.open(path), caption=key, use_container_width=True)
                else:
                    st.error(f"图片缺失: {key}")

def display_config_panel():
    """右侧配置面板"""
    st.header("⚙️ 控制面板")
    
    # 1. 索引文件输入
    idx_path = st.text_input("📝 索引 JSON 路径", value=st.session_state.get("index_path", ""))
    if st.button("🚀 点击加载数据"):
        data = load_index_json(idx_path)
        if data:
            st.session_state["index_path"] = idx_path
            st.session_state["data_list"] = data
            st.session_state["current_idx"] = 0
            st.rerun()

    st.divider()

    # 2. 状态保存文件路径
    qa_path = st.text_input("💾 结果保存路径", value=st.session_state.get("qa_path", "qa_results.json"))
    st.session_state["qa_path"] = qa_path

    if "data_list" in st.session_state:
        data_list = st.session_state["data_list"]
        curr_idx = st.session_state["current_idx"]
        item = data_list[curr_idx]

        # 进度条
        st.write(f"**当前进度:** {curr_idx + 1} / {len(data_list)}")
        st.progress((curr_idx + 1) / len(data_list))
        
        # QA 标记区
        st.markdown("### 质量检查")
        qa_results = load_qa_status(qa_path)
        # 实时回显已有的状态
        saved_status = qa_results.get(item["abs_path"], {}).get("is_good", False)
        
        is_good = st.checkbox("✅ 此样本合格 (OK)", value=saved_status, key=f"check_{curr_idx}")

        # 导航区
        st.markdown("---")
        c1, c2 = st.columns(2)
        
        # 定义保存逻辑，减少重复代码
        def move_and_save(offset):
            save_qa_status(qa_path, item, is_good)
            st.session_state["current_idx"] += offset
            st.rerun()

        if c1.button("⬅️ 上一个", use_container_width=True, disabled=curr_idx == 0):
            move_and_save(-1)
        
        if c2.button("下一个 ➡️", use_container_width=True, disabled=curr_idx == len(data_list) - 1):
            move_and_save(1)
        
        st.markdown("---")
        if st.button("💾 手动保存当前状态", use_container_width=True):
            save_qa_status(qa_path, item, is_good)
            st.toast("已保存！", icon="💾")

        if st.button("📂 打开本地目录", use_container_width=True):
            path = item["abs_path"]
            if os.name == 'nt': os.startfile(path)
            else: os.system(f'open "{path}"')

# --- 4. 主程序入口 ---

def main():
    st.set_page_config(layout="wide", page_title="3D 数据 QA 平台", page_icon="🔍")
    
    if "current_idx" not in st.session_state:
        st.session_state["current_idx"] = 0

    # 左右布局设置: 3:1 比例
    col_main, col_ctrl = st.columns([3, 1])

    with col_ctrl:
        display_config_panel()

    with col_main:
        if "data_list" in st.session_state:
            display_main_view(st.session_state["data_list"][st.session_state["current_idx"]])
        else:
            st.info("### 👋 欢迎使用 3D 数据 QA 平台\n请在右侧输入索引 JSON 文件路径以开始工作。")

if __name__ == "__main__":
    main()
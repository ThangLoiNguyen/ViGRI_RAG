cd /d D:\ViGRI_RAG
.venv\Scripts\activate
chcp 65001
python -m pytest -q
python run_pipeline.py --raw-dir data\raw --test-dir data\test --backend ollama --model qwen2.5:7b --llm-scope env --workers 1
streamlit run app.py
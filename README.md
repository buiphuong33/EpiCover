# EpiCover

B-cell epitope prediction from antigen structure, using ESM-C embeddings and an equivariant graph network over surface regions.

## Environment Install
```bash
git clone https://github.com/buiphuong33/EpiCover.git
cd EpiCover

conda create -n EpiCover python=3.10 -y
conda activate EpiCover

pip install -r requirements.txt
pip install torch-scatter torch-sparse torch-cluster torch-spline-conv -f https://data.pyg.org/whl/torch-2.5.0+cu124.html
pip install -e .
```

## Inference
```python
from bce.antigen.antigen import AntigenChain

antigen_chain = AntigenChain.from_pdb(
    path='data/pdb/5i9q.pdb',
    id="5i9q",
    chain_id="A",
    token="your_esm_api_token_here"  # ESM API token used to extract ESM-C embeddings
)
antigen_chain.data_preparation(radius=19.0)

results = antigen_chain.predict(device_id=0, radius=18.0, k=7, encoder="esmc", use_gpu=False)
# results['predicted_epitopes'], results['predicted_probabilities'], ...
```

See [notebooks/example.ipynb](notebooks/example.ipynb) for a walkthrough.

## Evaluation
```bash
python -u main.py --mode eval --model_path models/base/20250626_110438/best_mcc_model.bin --radius 18.0 --k 7
```

## Training
```bash
python data_preparation.py --esm_token 'your_esm_api_token_here'
python main.py --mode train
```

## Acknowledgements
Built on the code released by Xu et al., *Bioinformatics* (2026), https://doi.org/10.1093/bioinformatics/btag006, under the MIT License (see [LICENSE](LICENSE)).

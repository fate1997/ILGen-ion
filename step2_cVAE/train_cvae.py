import argparse
import os
import pathlib

from moima.pipeline.vae_pipe import VAEPipe, VAEPipeConfig

pubchem_path = pathlib.Path(__file__).parent.parent / 'database' / 'pubchem'
output_path = pathlib.Path(__file__).parent.parent / 'output'

os.makedirs(output_path, exist_ok=True)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--ion-type', type=str, default='cation')
    args = parser.parse_args()
    ion_type = args.ion_type
    
    config = VAEPipeConfig(
        raw_path=str(pubchem_path / f'pubchem_{ion_type}s_scores.csv'),
        processed_path=str(output_path / f'pubchem_{ion_type}s_processed.pt'),
        desc=f'Pubchem_{ion_type}_scores',
        additional_cols=['y'],
        consider_label=True,
        num_classes=2,
        vocab_path=str(output_path / f'pubchem_{ion_type}s_vocab.pkl'),
        save_processed=True,
        force_reload=False,# `test` has passed
        save_interval=10,
        in_step_mode=False,
        log_interval=5,
        num_epochs=100,
        enc_num_layers=3,
        dec_num_layers=3,
        batch_size=128,
        latent_dim=128,
        seq_len=128,
        lr=1e-4,
        device='cuda:0',
        vocab_size=55
    )
    pipe = VAEPipe(config)
    pipe.train()

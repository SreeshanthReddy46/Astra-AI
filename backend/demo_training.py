"""
demo_training.py

End-to-end training and inference demonstration script.
"""
import os
import sys
import torch
import requests

from tokenizer.tokenizer import Tokenizer
from transformer.transformer import GPTDecoder
from training.dataloader import create_dataloader
from training.trainer import Trainer
from inference.generator import TextGenerator

# Sample text corpus in case download fails or is slow
MOCK_CORPUS = """
ROMEO:
Wouldst thou withdraw it? for what purpose, love?

JULIET:
But to be frank, and give it thee again.
And yet I wish but for the thing I have:
My bounty is as boundless as the sea,
My love as deep; the more I give to thee,
The more I have, for both are infinite.
I hear some noise within; dear love, adieu!
Anon, good nurse! Sweet Montague, be true.
Stay but a little, I will come again.

ROMEO:
O blessed, blessed night! I am afeard.
Being in night, all this is but a dream,
Too flattering-sweet to be substantial.

JULIET:
Three words, dear Romeo, and good night indeed.
If that thy bent of love be honorable,
Thy purpose marriage, send me word to-morrow,
By one that I'll procure to come to thee,
Where and what time thou wilt perform the rite;
And all my fortunes at thy foot I'll lay
And follow thee my lord throughout the world.

NURSE:
[Within] Madam!

JULIET:
I come, anon!--But if thou mean'st not well,
I do beseech thee--

NURSE:
[Within] Madam!

JULIET:
By and by, I come!--
To cease thy suit, and leave me to my grief:
To-morrow will I send.

ROMEO:
So thrive my soul--

JULIET:
A thousand times good night!

ROMEO:
A thousand times the worse, to want thy light.
Love goes toward love, as schoolboys from their books,
But love from love, toward school with heavy looks.
""" * 50 # Duplicate to make it a bit larger for training

def get_corpus(path="sample_corpus.txt") -> str:
    """
    Get the text corpus, downloading from TinyShakespeare if possible, or using mock text.
    """
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
            
    print("Attempting to download TinyShakespeare corpus...")
    url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
    try:
        # We disable verification if needed due to SSL issues, but try standard download first
        r = requests.get(url, timeout=10, verify=False)
        if r.status_code == 200:
            text = r.text[:100000] # Take the first 100KB for rapid local training
            with open(path, "w", encoding="utf-8") as f:
                f.write(text)
            print(f"Downloaded TinyShakespeare (100KB) and saved to '{path}'")
            return text
    except Exception as e:
        print(f"Download failed: {e}. Falling back to built-in mock corpus.")
        
    with open(path, "w", encoding="utf-8") as f:
        f.write(MOCK_CORPUS)
    return MOCK_CORPUS

def main():
    print("=== AstraGPT: End-to-End Demo ===")
    
    # 1. Fetch corpus
    corpus = get_corpus()
    
    # 2. Train tokenizer
    vocab_size = 512
    tokenizer_path = "checkpoints/demo_tokenizer.json"
    tokenizer = Tokenizer()
    tokenizer.add_special_tokens(["<|endoftext|>", "<|pad|>"])
    
    print("Training custom Byte-Pair Encoding (BPE) tokenizer...")
    tokenizer.train(corpus, vocab_size=vocab_size, verbose=False)
    tokenizer.save(tokenizer_path)
    print(f"Saved trained BPE tokenizer to '{tokenizer_path}'")
    
    # 3. Tokenize corpus
    print("Tokenizing corpus...")
    token_ids = tokenizer.encode(corpus)
    print(f"Corpus token count: {len(token_ids)}")
    
    # 4. Prepare PyTorch Dataset and DataLoader
    seq_len = 32
    batch_size = 16
    dataloader = create_dataloader(token_ids, seq_len=seq_len, batch_size=batch_size, shuffle=True)
    print(f"Created DataLoader with {len(dataloader)} batches.")
    
    # 5. Initialize GPTDecoder model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    model = GPTDecoder(
        vocab_size=vocab_size + 2, # +2 for special tokens
        d_model=128,
        n_heads=4,
        d_ff=256,
        n_layers=3,
        max_seq_len=64,
        dropout=0.1,
        tie_weights=True
    )
    model.to(device)
    print(f"Initialized GPTDecoder with {sum(p.numel() for p in model.parameters()):,} parameters.")
    
    # 6. Setup Optimizer and Trainer
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        device=device,
        gradient_accumulation_steps=1,
        max_grad_norm=1.0,
        checkpoint_dir="checkpoints"
    )
    
    # Run training for 3 epochs (very quick, just to show it works)
    epochs = 3
    print(f"Starting model training for {epochs} epochs...")
    for epoch in range(1, epochs + 1):
        metrics = trainer.train_epoch(dataloader, epoch)
        print(f"Epoch {epoch} complete | Loss: {metrics['loss']:.4f} | Perplexity: {metrics['perplexity']:.2f}")
        trainer.save_checkpoint(epoch, metrics['loss'], filename=f"demo_model_epoch_{epoch}.pt")
        
    print("Training complete! Loading latest checkpoint...")
    trainer.load_checkpoint(filename=f"demo_model_epoch_{epochs}.pt")
    
    # 7. Text Generation Demo
    print("\n=== Generation Demo ===")
    generator = TextGenerator(model, tokenizer, device)
    
    prompts = [
        "ROMEO:\nWouldst thou",
        "JULIET:\nThree words",
        "NURSE:\n"
    ]
    
    for prompt in prompts:
        print(f"\n--- Prompt: {repr(prompt)} ---")
        
        # Greedy generation
        res_greedy = generator.generate(prompt, max_new_tokens=30, temperature=0.0)
        print(f"[Greedy Generation]:\n{res_greedy['generated_text']}")
        
        # Sampling generation (temperature=0.8, top_k=10)
        res_sample = generator.generate(prompt, max_new_tokens=30, temperature=0.8, top_k=10)
        print(f"[Sampled (Temp=0.8, Top-K=10)]:\n{res_sample['generated_text']}")
        
        # Beam search generation
        res_beam = generator.generate_beam(prompt, beam_width=3, max_new_tokens=20)
        print(f"[Beam Search (Width=3)]:\n{res_beam['generated_text']}")

if __name__ == "__main__":
    main()

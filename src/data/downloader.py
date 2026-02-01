"""Download and extract histopathology dataset from HuggingFace."""
import argparse
import csv
from pathlib import Path
from typing import Optional

from datasets import load_dataset
from PIL import Image
from tqdm import tqdm

from ..utils.logger import setup_logger

logger = setup_logger(__name__)


def download_split(
    split: str,
    output_dir: str,
    limit: Optional[int] = None,
    streaming: bool = True,
) -> int:
    """
    Download and extract a dataset split.
    
    Streams from HuggingFace and saves images incrementally.
    Optionally limits to first N examples.
    
    Args:
        split: 'train', 'validation', or 'test'
        output_dir: Directory to save images and manifest
        limit: Max number of images to download (None = all)
        streaming: Stream from HF without downloading parquet
    
    Returns:
        Number of images downloaded
    """
    output_path = Path(output_dir) / split
    output_path.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"Downloading {split} split (limit={limit})...")
    
    ds = load_dataset(
        "dbzadnen/breast-histopathology-images",
        split=split,
        streaming=streaming,
    )
    
    if limit:
        ds = ds.take(limit)
    
    manifest_rows = []
    
    for idx, sample in enumerate(tqdm(ds, desc=f"Extracting {split}")):
        try:
            image = sample['image']
            label = int(sample['label'])
            
            # Convert to RGB if needed
            if isinstance(image, Image.Image):
                if image.mode != 'RGB':
                    image = image.convert('RGB')
            else:
                raise ValueError(f"Unexpected image type: {type(image)}")
            
            # Save image
            filename = f"{split}_{idx:06d}_label{label}.png"
            filepath = output_path / filename
            image.save(filepath, format='PNG')
            
            # Record in manifest
            manifest_rows.append({
                'filename': filename,
                'label': label,
            })
            
            if (idx + 1) % 1000 == 0:
                logger.info(f"  Processed {idx + 1} images...")
        
        except Exception as e:
            logger.warning(f"Error processing sample {idx}: {e}")
            continue
    
    # Write manifest
    manifest_file = output_path / "manifest.csv"
    with open(manifest_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['filename', 'label'])
        writer.writeheader()
        writer.writerows(manifest_rows)
    
    logger.info(f"✓ {split}: {len(manifest_rows)} images saved to {output_path}")
    logger.info(f"✓ Manifest: {manifest_file}")
    
    return len(manifest_rows)


def main():
    parser = argparse.ArgumentParser(
        description="Download breast histopathology dataset from HuggingFace"
    )
    parser.add_argument(
        '--split',
        choices=['train', 'validation', 'test', 'all'],
        default='all',
        help='Dataset split to download'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default='data/processed',
        help='Directory to save processed images'
    )
    parser.add_argument(
        '--limit',
        type=int,
        default=None,
        help='Limit number of images per split (default: all)'
    )
    parser.add_argument(
        '--no-streaming',
        action='store_true',
        help='Download full parquet (not recommended for low-disk systems)'
    )
    
    args = parser.parse_args()
    
    splits = ['train', 'validation', 'test'] if args.split == 'all' else [args.split]
    total = 0
    
    for split in splits:
        count = download_split(
            split=split,
            output_dir=args.output_dir,
            limit=args.limit,
            streaming=not args.no_streaming,
        )
        total += count
    
    logger.info(f"\n✓ Total images downloaded: {total}")


if __name__ == '__main__':
    main()

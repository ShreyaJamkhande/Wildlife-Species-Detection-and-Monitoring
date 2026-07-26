"""
Enhanced Wildlife Video Downloader
Downloads sample wildlife videos for testing tracking and detection.
"""

import urllib.request
import sys
from pathlib import Path
import json

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.utils import get_logger

logger = get_logger(__name__)


# Free wildlife video URLs (smaller samples for quick testing)
SAMPLE_VIDEOS = {
    'deer_walking': {
        'url': 'https://cdn.pixabay.com/video/2020/04/19/35907-413292046_large.mp4',
        'filename': 'deer_walking.mp4',
        'size': '~5 MB',
        'description': 'Deer walking in forest'
    },
    'lion_safari': {
        'url': 'https://cdn.pixabay.com/video/2019/03/29/22598-328092976_large.mp4',
        'filename': 'lion_safari.mp4',
        'size': '~8 MB',
        'description': 'Lions in safari environment'
    },
    'elephant_herd': {
        'url': 'https://cdn.pixabay.com/video/2021/08/10/84897-586961433_large.mp4',
        'filename': 'elephant_herd.mp4',
        'size': '~12 MB',
        'description': 'Elephant herd walking'
    },
    'zebra_grazing': {
        'url': 'https://cdn.pixabay.com/video/2020/05/19/40124-422143544_large.mp4',
        'filename': 'zebra_grazing.mp4',
        'size': '~6 MB',
        'description': 'Zebras grazing in savanna'
    },
    'fox_wildlife': {
        'url': 'https://cdn.pixabay.com/video/2022/01/18/104866-667684455_large.mp4',
        'filename': 'fox_wildlife.mp4',
        'size': '~7 MB',
        'description': 'Fox in natural habitat'
    },
}


def download_progress_hook(count, block_size, total_size):
    """Display download progress."""
    percent = int(count * block_size * 100 / total_size)
    mb_downloaded = (count * block_size) / (1024 * 1024)
    mb_total = total_size / (1024 * 1024)
    
    # Update progress bar
    bar_length = 40
    filled = int(bar_length * percent / 100)
    bar = '█' * filled + '░' * (bar_length - filled)
    
    print(f'\r  [{bar}] {percent}% ({mb_downloaded:.1f}/{mb_total:.1f} MB)', end='', flush=True)


def download_video(video_key: str, output_dir: str = 'data/raw/videos'):
    """
    Download a specific video.
    
    Args:
        video_key: Key from SAMPLE_VIDEOS dict
        output_dir: Directory to save video
    """
    if video_key not in SAMPLE_VIDEOS:
        logger.error(f"Unknown video: {video_key}")
        return False
    
    video_info = SAMPLE_VIDEOS[video_key]
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    filepath = output_path / video_info['filename']
    
    if filepath.exists():
        print(f"  ✓ {video_info['filename']} (already exists)")
        return True
    
    print(f"\n📹 Downloading: {video_info['description']}")
    print(f"  File: {video_info['filename']} ({video_info['size']})")
    
    try:
        urllib.request.urlretrieve(
            video_info['url'],
            filepath,
            reporthook=download_progress_hook
        )
        print(f"\n  ✓ Downloaded successfully!")
        return True
        
    except Exception as e:
        print(f"\n  ✗ Failed: {e}")
        logger.error(f"Failed to download {video_key}: {e}")
        return False


def download_all_videos(output_dir: str = 'data/raw/videos'):
    """Download all sample videos."""
    print(f"\n{'='*60}")
    print(f"Downloading Wildlife Videos")
    print(f"{'='*60}")
    
    success_count = 0
    total_count = len(SAMPLE_VIDEOS)
    
    for video_key in SAMPLE_VIDEOS.keys():
        if download_video(video_key, output_dir):
            success_count += 1
    
    print(f"\n{'='*60}")
    print(f"✅ Downloaded {success_count}/{total_count} videos")
    print(f"   Location: {output_dir}")
    print(f"{'='*60}\n")
    
    return success_count


def list_available_videos():
    """List all available videos for download."""
    print(f"\n{'='*60}")
    print(f"Available Wildlife Videos")
    print(f"{'='*60}\n")
    
    for idx, (key, info) in enumerate(SAMPLE_VIDEOS.items(), 1):
        print(f"{idx}. {info['description']}")
        print(f"   File: {info['filename']} ({info['size']})")
        print(f"   Source: Pixabay (Free)")
        print()
    
    print(f"Total: {len(SAMPLE_VIDEOS)} videos")


def create_playlist():
    """Create a playlist file for easy access."""
    playlist_path = Path('data/raw/videos/playlist.txt')
    playlist_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(playlist_path, 'w') as f:
        f.write("# Wildlife Video Playlist\n")
        f.write("# Use these videos to test the monitoring system\n\n")
        
        for key, info in SAMPLE_VIDEOS.items():
            f.write(f"# {info['description']}\n")
            f.write(f"{info['filename']}\n\n")
    
    print(f"✓ Playlist created: {playlist_path}")


if __name__ == "__main__":
    print("""
╔══════════════════════════════════════════════════════════╗
║                                                          ║
║   Wildlife Video Downloader                             ║
║                                                          ║
╚══════════════════════════════════════════════════════════╝
    """)
    
    print("Choose an option:")
    print("1. List available videos")
    print("2. Download all videos")
    print("3. Download specific video")
    print()
    
    choice = input("Enter choice (1-3): ").strip()
    
    if choice == '1':
        list_available_videos()
    
    elif choice == '2':
        count = download_all_videos()
        create_playlist()
        print("\n💡 Test in GUI:")
        print("   1. Select 'Video File' in dropdown")
        print("   2. Click 'Browse...'")
        print("   3. Navigate to data/raw/videos/")
        print("   4. Select any .mp4 file")
        print("   5. Click 'Play' and watch tracking!")
    
    elif choice == '3':
        list_available_videos()
        print()
        video_keys = list(SAMPLE_VIDEOS.keys())
        try:
            idx = int(input(f"Enter video number (1-{len(video_keys)}): ")) - 1
            if 0 <= idx < len(video_keys):
                download_video(video_keys[idx])
            else:
                print("Invalid number")
        except ValueError:
            print("Invalid input")
    
    else:
        print("Invalid choice")
    
    print("\n✨ Done!")

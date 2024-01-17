from PIL import Image, ImageSequence
import os

def create_gif(base_name, image_dir='./', gif_duration_seconds=30, extension='.png'):
    # Get a list of all image files in the directory
    image_files = [f for f in os.listdir(image_dir) if f.startswith(base_name) and f.endswith(extension)]

    # Sort the image files based on their numbering
    image_files.sort(key=lambda x: int(x[len(base_name):-len(extension)]))

    # Check if there are any image files
    if not image_files:
        print("No image files found in the directory.")
        return

    # Calculate the duration of each frame in the GIF
    frame_duration = int((gif_duration_seconds / len(image_files)) * 1000) # Duration in milliseconds

    # Open the images
    images = [Image.open(os.path.join(image_dir, img_file)) for img_file in image_files]

    # Save the images as an animated GIF
    gif_path = os.path.join(image_dir, f'{base_name}.gif')
    images[0].save(gif_path, save_all=True, append_images=images[1:], duration=frame_duration, loop=0)

    print(f"Animated GIF created successfully at {gif_path}")

# Example usage
create_gif('out_', './out', 10)

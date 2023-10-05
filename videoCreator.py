import cv2
import os

def createVideo(base_name, image_dir = './', video_duration_seconds = 10, extension = '.png'):

    # Get a list of all PNG files in the directory
    image_files = [f for f in os.listdir(image_dir) if f.startswith(base_name) and f.endswith(extension)]

    # Sort the image files based on their numbering
    image_files.sort(key=lambda x: int(x[len(base_name):-len(extension)]))

    # Check if there are any image files
    if not image_files:
        print("No image files found in the directory.")
        return

    # Calculate the FPS based on the duration and the number of image files
    fps = len(image_files) / video_duration_seconds

    # Load the first image to infer its resolution
    first_image_path = os.path.join(image_dir, image_files[0])
    first_image = cv2.imread(first_image_path)
    frame_height, frame_width, _ = first_image.shape

    # Define the codec and create a VideoWriter object
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # You can change the codec as needed (e.g., 'XVID', 'MJPG', 'DIVX')
    output_video = cv2.VideoWriter(f'{base_name}_vid.mp4', fourcc, fps, (frame_width, frame_height))

    # Loop through the sorted image files and add them to the video
    for image_file in image_files:
        image_path = os.path.join(image_dir, image_file)
        frame = cv2.imread(image_path)
        output_video.write(frame)

    # Release the VideoWriter
    output_video.release()

    print("Video created successfully!")

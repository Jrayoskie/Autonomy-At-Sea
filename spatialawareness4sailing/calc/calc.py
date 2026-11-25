# External
import torch
import torchvision.transforms as transforms
import io
from PIL import Image
from datetime import datetime
import numpy as np
from pathlib import Path
# Internal
import segmentation_models_pytorch as smp

class Calc:
    def __init__(self):
        self.wind_direction = -1
        self.latitude = -1
        self.longitude = -1
        self.distances = {}
        self.processing_image = False
        self.processing_distances = False
        self.NUM_SEGMENTS = 60 # Number of segments to divide the image into. Adjust higher for better accuracy, lower for faster processing.
        # Load the model from the smp library
        self.model = smp.Unet(
            encoder_name="resnet34",
            encoder_weights=None,
            in_channels=3,
            classes=1,
            activation=None,
        )
        checkpoint = torch.load('SMP_UNET_resnet34_8bib_epoch_42.pth', map_location=torch.device('cpu'), weights_only=False)
        state_dict = checkpoint['model_state_dict']
        new_state_dict = {}
        for k, v in state_dict.items():
            if k.startswith('module.'):
                new_state_dict[k[7:]] = v
            else:
                new_state_dict[k] = v
        self.model.load_state_dict(new_state_dict)
        # Set the model to cpu for inference
        self.model.to(torch.device('cpu'))
        # Set the model to evaluation mode
        self.model.eval()

    def set_current_image(self, image_file: bytes):
        '''
        Sets the current image to be processed.

        Args:
            image_file (bytes): Image file to be processed.
        Raises:
            ValueError: If the image is not valid.
        '''
        # if image is not valid, raise exception
        # what does image validation look like?
        self.current_image = image_file
        
    def set_current_wind_direction(self, new_wind_direction: float):
        '''
        Sets the current wind direction.

        Args:
            new_wind_direction (float): Wind direction in degrees.
        Raises:
            ValueError: If the wind direction is not valid.
        '''
        if new_wind_direction < 0 or new_wind_direction > 360:
            raise ValueError("Wind direction must be between 0 and 360 degrees.")
        self.wind_direction = new_wind_direction

    def set_current_latitude(self, new_latitude: float):
        '''
        Sets the current latitude.

        Args:
            new_latitude (float): Latitude in degrees.
        Raises:
            ValueError: If the latitude is not valid.
        '''
        if new_latitude < -90 or new_latitude > 90:
            raise ValueError("Latitude must be between -90 and 90 degrees.")
        self.latitude = new_latitude

    def set_current_longitude(self, new_longitude: float):
        '''
        Sets the current longitude.

        Args:
            new_longitude (float): Longitude in degrees.
        Raises:
            ValueError: If the longitude is not valid.
        '''
        if new_longitude < -180 or new_longitude > 180:
            raise ValueError("Longitude must be between -180 and 180 degrees.")        
        self.longitude = new_longitude
 
    def preprocess_image(self):
        '''
        Opens current image stream as an image, resize it, and convert it to a tensor.

        Raises:
            Exception: If there is an error during image preprocessing.
        '''
        try:
            self.current_image = Image.open(io.BytesIO(self.current_image)).convert("RGB")
            transform = transforms.Compose([
                transforms.Resize((512,1024)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5], std=[0.5])
            ])
            self.current_image = transform(self.current_image).unsqueeze(0)
        except Exception as e:
            print(f"Error during image preprocessing: {e}")
            raise e
        
    def process_mask(self):
        '''
        Converts tensor to an image ready for saving or processing.

        Raises:
            Exception: If there is an error during image processing.
        '''
        try:
            self.mask = self.mask.squeeze().cpu()
            self.mask = torch.sigmoid(self.mask)
            self.mask = (self.mask > 0.5).float()
            self.mask = (self.mask*255).byte()
            temp_mask = transforms.ToPILImage()(self.mask)
            self.save_image(temp_mask)
            self.mask = self.mask.numpy()
        except Exception as e:
            print(f"Error during image processing: {e}")
            raise e

    def compute_new_mask(self):
        '''
        Calls the model to perform image segmentation on the current image. Perform distance estimation on the resulting mask.

        Raises:
            SystemError: If the image is still processing.
        '''
        if self.processing_image:
            raise SystemError("Already processing an image.")
        self.processing_image = True
        
        # Keep time metrics for now for performance evaluation as we optimize and change the model.
        start = datetime.now()

        # Preprocess the image (resize and turn from bytes to tensor)
        try:
            self.preprocess_image()
            processing_time = datetime.now()
            print(f"Image preprocessed in {processing_time - start}")
        except Exception as e:
            print(f"Error during image preprocessing: {e}")
            self.processing_image = False
            raise e

        # Perform image segmentation on the image
        try:
            with torch.no_grad():
                self.mask = self.model(self.current_image)
        except Exception as e:
            print(f"Error during image segmentation: {e}")
            self.processing_image = False
            raise e
        
        mask_time = datetime.now()
        print(f"Image segmented in {mask_time - processing_time}")

        # Process the mask to be saved or used for distance estimation
        try:
            self.process_mask()
        except Exception as e:
            print(f"Error during mask processing: {e}")
            self.processing_image = False
            raise e
        mask_processing_time = datetime.now()
        print(f"Mask processed in {mask_processing_time - mask_time}")

        self.processing_image = False
        
        return self.distance_estimation()
    

    def distance_estimation(self):
        '''
        Estimate the distance to land based on pixel height of the resulting image segmentation mask.

        Raises:
            SystemError: If distances are still processing.
        '''
        if self.processing_distances:
            raise SystemError("Already processing distances.")
        self.processing_distances = True
        
        # Step 1: Ignore the boat in the bottom of the image and pretend it is water.
        self.ignore_occlusion_zone() # Default occlusion zone until a precise one is calculated for the current camera config.

        # Step 2: Divide mask into equalish pixel segments 
        segment_width = self.mask.shape[0] // self.NUM_SEGMENTS

        # Step 3: Calculate the real distance to the closest black pixel in each segment
        for i in range(self.NUM_SEGMENTS):
            start_col = i * segment_width
            end_col = start_col + segment_width
            segment = self.mask[:, start_col:end_col]

            max_black_pixel = self.closest_black_pixel(segment)
            distance = self.calculate_distance(max_black_pixel)
            segment_range = 360 / self.NUM_SEGMENTS # Calculate the angle range for each segment
            segment_angle = (i * segment_range) + (segment_range / 2) # Calculate the angle for the center of the segment
            self.distances[segment_angle] = distance

        self.processing_distances = False

    def ignore_occlusion_zone(self, occlusion_zone: np.array = None):
        '''
        Turns the input occlusion zone into a mask of 1's to simulate water in the occlusion zone. This is to ignore the boat that shows up in the bottom of the image.

        Args:
            mask (torch.Tensor): The mask to ignore the occlusion zone in.
            occlusion_zone (np.Array): The occlusion zone to ignore.

        Returns:
            torch.Tensor: The mask with the occlusion zone ignored.
        '''
        if occlusion_zone is None:
            self.mask[380:, :] = 255 # Arbitrary mask right now that should result in a sufficient area to test.
        else:
            h, w = occlusion_zone.shape
            self.mask[:h, :w][occlusion_zone != 0] = 255
    
    def closest_black_pixel(self, segment: np.array) -> int:
        '''
        Finds the maximum black pixel in the input segment, in an image, this pixel is the "closest" to the camera. The maximum pixel will be used to determine distance for the entire segment.

        Args:
            segment (np.array): The segment to find the closest black pixel in.

        Returns:
            int: The index of the closest black pixel.
        '''
        black_pixels = np.where(segment == 0)[0]
        if black_pixels.size == 0:
            return 0 
        return black_pixels.max()
    
    def calculate_distance(self, closest_black_pixel: int) -> float:
        '''
        Calculate the distance to the closest black pixel.

        Args:
            closest_black_pixel (int): The y-coordinate of the closest black pixel.

        Returns:
            float: The distance estimate in feet to the closest black pixel.
        '''
        # The current formula is a placeholder and should be replaced with a more accurate formula.
        # The formula is based on camera height of 37 5/16 inches and accuracy is within a few feet of actual distance within 80 feet and a mask size of 512x1024. It is completely out of line for a mask size of 256x512.
        distance = 75.95729 + (2047468000 - 75.95729) / (1 + ((closest_black_pixel / 138.6823)**23.52245)) # calculated in inches for accuracy
        distance = distance / 12 # convert to feet
        return distance

    def filter_upwind_angles(self):
        '''
        Filters out upwind segments from the distances dictionary. This is a placeholder for now and should be replaced with a more accurate implementation.
        '''

        min_angle = self.wind_direction - 45
        max_angle = self.wind_direction + 45
        if min_angle < 0:
            min_angle += 360
        if max_angle > 360:
            max_angle -= 360

        new_distances = {}
        for angle, dist in self.distances.items():
            if min_angle < max_angle:
                if not (min_angle <= angle <= max_angle):
                    new_distances[angle] = dist
            else:
                if not (angle >= min_angle or angle <= max_angle):
                    new_distances[angle] = dist

        self.distances = dict(sorted(new_distances.items()))

    def get_distances(self) -> dict[int, float] | dict[str, str]:
        '''
        Returns the distances dictionary. If the image is still processing, raises a SystemError.
        
        Returns:
            dict[int, float]: The distances dictionary.
        Raises:
            SystemError: If the image is still processing.
            '''
        if self.processing_image:
            raise SystemError("Image is still processing.")
        elif self.processing_distances:
            raise SystemError("Distances are still processing.")
        else:
            return self.distances

    # TODO: Testing method. Delete when no longer needed.
    def save_image(self, temp_mask: Image):
        output_dir = Path(__file__).resolve().parent.parent / "api" / "images"
        output_dir.mkdir(parents=True, exist_ok=True)
        temp_mask.save(output_dir / "test_mask.png")
        print("Image saved.")

# This function is commented out due to the sponsor not requiring it, but it is left here for future reference or desire to implement.
"""    
    def filter_upwind_angles(self):
        '''
        Filters out upwind segments from the distances dictionary.
        '''

        min_angle = self.wind_direction - 45
        max_angle = self.wind_direction + 45
        if min_angle < 0:
            min_angle += 360
        if max_angle > 360:
            max_angle -= 360

        new_distances = {}
        for angle, dist in self.distances.items():
            if min_angle < max_angle:
                if not (min_angle <= angle <= max_angle):
                    new_distances[angle] = dist
            else:
                if not (angle >= min_angle or angle <= max_angle):
                    new_distances[angle] = dist

        self.distances = dict(sorted(new_distances.items()))
"""
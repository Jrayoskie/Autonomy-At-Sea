# Autosailor README
## Project Description
Autosailor is a computer vision project designed to assist a sailboat with autonomous navigation. The project consists of three main components - a user-facing API provided through FastAPI, an image segmentation model built on PyTorch U-Net architecture, and a distance calculation module designed to calculate safe navigation routes for the boat. This project is intentionally abstracted away from any particular sailboat specific technology with the goal of being able to deploy it on top of any existing remote sailing vessel with similar hardware. This README will explain how to set up this repo on your device, the project structure, how to get the program running, and expected inputs and outputs to interface with the program.

## Project Details
This project is completed as a part of CS490 - Computer Science Capstone project at California State University, San Marcos.  
The sponsorship party for this project is Naval Postgraduate School, Monterey Bay, via Thomas Kline.  
For questions regarding project specific information, contact Mr. Kline at thomas.kline@nps.edu.    

## Project Setup
To clone the repo onto your local device, navigate to the root directory that you want your project located and run  
`git clone git@github.com:jakezacharia/autosailor.git`.  
This will clone the project repository into a directory named autosailor on your device.

## Project Structure
### API 
`api.py` contains the FastAPI application code that acts as the user-facing API service to interact with the program backend. This script contains two API endpoints.  
* `set_parameters`: Post reaquest that takes wind direction `wdir`, latitude `lat`, longitude `lon`, and an image `file` as arguments.  
* `get_distances`: Get request that provides a dictionary of distances at explicit angles relative the boat's heading.  

When the server is running, documentation can be found at `http://127.0.0.1:8000/docs` or `http://localhost:8000/docs`.

### Vision
`model.pth` is the U-Net image segmentation model that was trained and developed by our team. This model was trained on over 7000 annotated images segmenting water from everything else to provide us with a clear depiction of safe, navigable waters. This model accepts any image input size as long as it is divisible by 32. The model is intentionally built to be lightweight and able to run on low-performance hardware. Once an image is loaded for evaluation, an output mask is expected within a few seconds.

### Distance Calculator
`calc.py` is the backend functionality of the project. This script directly interacts with the API and controls all of the moving parts behind the scene. When parameters are sent via API, the backend immediately begins processing the output. It sends the image through the image segmentation model for evaluation. Once evaluation is complete, and the resulting mask is returned, it immediately begins evaluating the mask to determine allowable sailing distances in all directions. Once all distances are calculated, it will then determine the relative wind direction based on the boat's bearing to ensure that directions are not provided in an upwind direction. When the API is called again to request directions, the resulting distances are returned to the user.

## Running the Program
### Launching the API server
To launch the API server, in a terminal within the project directory, run `fastapi dev /path/to/api.py` or `uvicorn /path/to/api:app`. This will launch the server on port 8000.

### Calling the API
The API endpoints can be accessed via a separate terminal using curls commands:  
* Post: `curl -F 'file=@path/to/image.png' 'http://127.0.0.1:8000/set_parameters?wdir=0&lat=0&lon=0'` where file is the path to your image, and wdir, lat, and lon are the current parameters of the boat.
* Get: `curl 'http://127.0.0.1:8000/get_distances'` which will return a JSON response of all available distances.

To access the API endpoints programatically, in your program implement the following:  
[See Demonstrated Usage](#demonstrated-usage)

### Expected inputs
The expected inputs to the API can also be found at `http://localhost:8000/docs` when running the server.
* `wdir` (float): The current wind direction relative to the boat's heading.
* `lat` (float): The current latitude in degrees format.
* `lon` (float): The current longitude in degrees format.
* `file` (PNG): Path to the image for evaluation in PNG format.  

### Expected outputs
The expected outputs from the API can also be found at `http://localhost:8000/docs` when running the server.
* `distances` (dict): A JSON response containing each angle relative to the boat's bearing and the associated sailable distance in that direction.

## Demonstrated usage
Once the server is running, it will be accessible via `127.0.0.1:8000` assuming that port 8000 is available on your device. The following steps will demonstrate how to access the API and program via a python script.

1. Install requests library within your program.
```python
pip install requests
```
2. Import necessary libraries
```python
import requests
import time
```
3. Define the input variables and the url
```python
# Define input variables received from installed sensors
lat = 29.71699056697068 # Example value
lon = -95.39082185891081 # Example value
wdir = 20 # Example value
# Define the file to be uploaded
file_path = "test_image.png" # Example file path
# Define the API endpoint URL
post_url = "http://127.0.0.1:8000/set_parameters"
```
4. Open the file and make the Post request
```python
with open(file_path, "rb") as file:
    # Define the files parameter
    files = {
        "file": (file_path, file, "image/png")
    }
    # Make the POST request
    response = requests.post(
        post_url,
        params={"lat": lat, "lon": lon, "wdir": wdir},
        files=files
    )
```
5. Verify response code
```python
if response.status_code == 200:
    # API call is successful
    # Response Text:
    # {"message":"Image and wind direction set OK. Processing Image..."}
else:
    print("Failed to upload file. Status code:", response.status_code)
    print("Response:", response.text)
```
6. Wait for image processing to complete
```python
time.sleep(10) # Adjust time based on machine performance and need, 10 is conservatively safe
```
7. Define the url for the follow-on Get request
```python
get_url = "http://127.0.0.1:8000/get_distances"
```
8. Make the Get request
```python
response = requests.get(api_url)
```
9. Verify response code
```python
if response.status_code == 200:
    # API call is successful
    # Process path as desired
else:
    print("Failed to retrieve distances. Status code:", response.status_code)
    print("Response:", response.text)
```
10. Example API response
```python
'''
{
    "distances": {
        "69": 22.23195520611131,
        "75": 25.198944150640813,
        "81": 25.198944150640813,
        "87": 25.198944150640813,
        "93": 23.649348067881593,
        "99": 25.198944150640813,
        "105": 25.198944150640813,
        ...
        "333": 41.01373308416802
    }
}
'''
```
11. Accessing the information within the response
```python
# Process the API response
distances = response.json()

# Access a specific angle
print(distances.get("distances").get("3"))
'''
Output
None
'''

print(distances.get("distances").get("99"))
'''
Output
25.198944150640813
'''

# Access all angle segments
for angle, distance in distances["distance"].items():
    print(f'Angle: {angle}')
    print(f'Distance: {distance}')
'''
Output
Angle: 69
Distance: 22.23195520611131
...
Angle: 333
Distance: 41.01373308416802
```
12. The distances response is a dict of dicts, detailing angles 3-357 in 6 degree increments, with the associated distances in feet, depending on `NUM_SEGMENTS`. The angle represents the centerpoint of each processed segment, calculated by `NUM_SEGMENTS` to provide the boat with a safe margin of error while not being excessively compute-intensive.


## Testing
The testing framework for this project uses `pytest` for all tests, and `httpx` for testing the API endpoints in a serverless fashion.
### test_api.py
All API endpoints are tested using `pytest` and `fastapi.testclient`. These modules are native to the FastAPI environment and are what led us to using `pytest` for all of our testing. This allows up to spin up a test client in the background to test all API endpoints and subsequent function calls without booting up the full-blown API server.
### test_calc.py
All calc class functons are tested using `pytest`. This allows us to set up a `Calc` object using `@pytest.fixture(scope="session")` that will be used for entire duration of the testing process, since loading the image segmentation model into memory is expensive.

### Running Tests
If using VSCode, navigate to the testing panel on the left edge toolbar, denoted by the flask icon. Simply click the "play" button to "Run Test" on the root directory, `autosailor`, to run all tests across autosailor directories.  

Tests can also be run from the command line. Navigate to the root directory of the project, `path/to/autosailor`, and enter the command `pytest`. This will compile and run all tests, providing an output of pass and fail.

## Visualizations
### What is this script:
A tool for visualizing the water segmentation predictions from a trained U-Net model. There are two visualization scripts available:

1. **visualize.py**: Creates simple overlays of model predictions on input images
2. **mask-comparison.py**: Creates detailed comparison visualizations between ground truth masks and model predictions

### How to use visualize.py:
1. Ensure you have a trained U-Net model checkpoint in the 'checkpoints' directory.
2. Run the script with the desired session ID and image height and width.
    Ex. 
    `python visualize.py --session_id abc1`
    Available parameters:
    - `--session_id`: ID of the trained model (required if path_to_model is not provided)
    - `--img_height`: Image height after resize (default: 512)
    - `--img_width`: Image width after resize (default: 1024)
    - `--path_to_images`: Path to the images to process
    - `--path_to_model`: Path to the model checkpoint
    - `--output_path`: Path to save the output masks

### How to use mask-comparison.py:
1. Ensure you have both input images and their corresponding ground truth masks.
2. Run the script with the desired parameters:
    Ex.
    `python mask-comparison.py --session_id abc1`
    Available parameters:
    - `--session_id`: ID of the trained model (required)
    - `--img_height`: Image height after resize (default: 512)
    - `--img_width`: Image width after resize (default: 1024)
    - `--path_to_images`: Path to the input images
    - `--path_to_masks`: Path to the ground truth masks
    - `--num_samples`: Number of random samples to visualize (default: 10)

### Output Formats:
1. **visualize.py** generates:
   - Simple overlay images showing model predictions in red over the original image
   - Files are saved as `overlay_<original_filename>` in the specified output directory

2. **mask-comparison.py** generates:
   - Detailed 2x2 comparison grid for each image showing:
     - Original image
     - Ground truth mask
     - Model prediction
     - Comparison visualization with:
       - True Positives (Green)
       - False Positives (Red)
       - False Negatives (Blue)
   - Performance metrics including:
     - True Positive percentage
     - False Positive percentage
     - False Negative percentage
   - Files are saved as `comparison_<index>.png` in the `<session_id>_results/result_masks` directory

### How to view the generated images:
1. The images will be saved in their respective output directories:
   - visualize.py: 'visualizations/predictions' directory (default)
   - mask-comparison.py: '<session_id>_results/result_masks' directory

2. Since there is no built-in viewer in SSH, you can use scp to copy the images to your local machine:
    Ex. 
    `scp <YOURUSERNAME>@hpc-login.csusm.edu:'/path/to/output/directory/image.png' .`
    (This will save the image directly into your current directory)

### How to change the image path:
1. Use the --path_to_images argument to specify the path to the images you want to process.
    Ex.
    `python visualize.py --session_id abc1 --path_to_images ./data/images`
    (The default path is ./data/images)

### How to change the model checkpoint:
1. Use the --checkpoint argument to specify the path to the model checkpoint you want to use.
    Ex.
    `python visualize.py --session_id abc1 --checkpoint ./checkpoints/model.pth`
    (The default checkpoint is ./checkpoints/model.pth)

### How to change output directory:
1. Use the --output_dir argument to specify the path to the directory you want to save the images to.
    Ex.
    `python visualize.py --session_id abc1 --output_dir./visualizations/predictions`
    (The default output directory is./visualizations/predictions)


## Project Contributors
David Barker, Jason Gray, Mitchell Karan, Alastair Raymond, Jacob Zacharia

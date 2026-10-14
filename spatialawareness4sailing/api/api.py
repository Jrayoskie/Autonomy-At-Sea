import sys
from fastapi import FastAPI, UploadFile, HTTPException, File, BackgroundTasks

from calc.calc import Calc

my_calc = Calc()

app = FastAPI()

@app.post("/set_parameters")
async def set_parameters(wdir: float, lat: float, lon: float, background_tasks: BackgroundTasks, file: UploadFile = File(...)) -> dict[str, str]:
    '''
    Post request to send image, wind direction, and GPS coordinates to the server for processing.

    Args:
        wdir (float): Wind direction in degrees.
        lat (float): Latitude in degrees.
        lon (float): Longitude in degrees.
        file (UploadFile): Image file to be processed.
    Returns:
        dict: A JSON response containing the status message.
    '''
    try:
        if (my_calc.processing_image):
            return {"message": "Already processing image"}
        my_calc.set_current_image(file.file.read())
        file.file.close()
        my_calc.set_current_wind_direction(wdir)
        background_tasks.add_task(my_calc.compute_new_mask)
        return {"message": "Image and wind direction set OK. Processing Image..."}
    except SystemError as e:
        return {"message": f"{e}"}
    except ValueError as e:
        return {"message": f"{e}"}
    except Exception as e:
        return {"message": f"{e}"}

@app.get("/get_distances")
async def get_distances() -> dict[str, dict[int, float]] | dict[str, str]:
    '''
    Get request to retrieve the distances from the server.

    Returns:
        dict: A JSON response containing the distances dict or an error message.
    '''
    try:
        distances = my_calc.get_distances()
        return {"distances": distances}
    except SystemError as e:
        return {"message": f"{e}"}
    except Exception as e:
        return {"message": f"{e} Invalid image or wind direction specified"}

# Curl commands

# curl -F 'file=@api/images/test_image.png' 'http://127.0.0.1:8000/set_parameters?wdir=0&lat=0&lon=0'

# curl 'http://127.0.0.1:8000/get_distances' 

# Launch server
# uvicorn api.api:app --reload
# fastapi dev /path/to/api.py

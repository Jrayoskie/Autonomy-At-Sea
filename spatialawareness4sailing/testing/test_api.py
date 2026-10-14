from fastapi.testclient import TestClient

import pytest

from api.api import app

# Reference
# https://fastapi.tiangolo.com/tutorial/testing/

client = TestClient(app)


def test_set_parameters_good(wdir=0, lat=0, lon=0, file='api/images/test_image.png'):
    response = client.post(
        "/set_parameters?wdir={}&lat={}&lon={}".format(wdir, lat, lon),
        files={"file": open(file, "rb")}
    )
    assert response.status_code == 200
    assert response.json() == {"message": "Image and wind direction set OK. Processing Image..."}

def test_set_parameters_bad(wdir=500, lat=0, lon=0, file='api/images/test_image.png'):

    response = client.post(
        "/set_parameters?wdir={}&lat={}&lon={}".format(wdir, lat, lon),
        files={"file": open(file, "rb")}
    )
    assert response.status_code == 200
    assert response.json() == {"message": "Wind direction must be between 0 and 360 degrees."}
   
    wdir = -500
    response = client.post(
        "/set_parameters?wdir={}&lat={}&lon={}".format(wdir, lat, lon),
        files={"file": open(file, "rb")}
    )
    assert response.status_code == 200
    assert response.json() == {"message": "Wind direction must be between 0 and 360 degrees."}

# helper function for test_set_parameters_in_progress to launch curl requests
async def helper_test_set_parameters_in_progress(wdir, lat, lon, file, params, output_list):
    import asyncio, subprocess

    process = await asyncio.create_subprocess_exec(
        *params, stdout=subprocess.PIPE, stderr=subprocess.PIPE
    )
    stdout, stderr = await process.communicate()

    # Store the output or error in the output list
    output_list.append(stdout.decode())

# Requires api server running
@pytest.mark.asyncio
async def test_set_parameters_in_progress(wdir=0, lat=0, lon=0, file='api/images/test_image.png'):
    import asyncio

    responses = []

    # Fire off multiple API requests concurrently
    file_path = '/home/eel52/autosailor/api/images/test_image.png'
    command = [
        'curl', 
        '-F', f'file=@{file_path}',
        'http://127.0.0.1:8000/set_parameters?wdir=0&lat=0&lon=0'
    ]
    print(f"Executing command: {' '.join(command)}")
    tasks = [
            asyncio.create_task(
                helper_test_set_parameters_in_progress(wdir, lat, lon, file, command, responses)
            ) for i in range(30)
    ]

    await asyncio.gather(*tasks)

    all_good = False

    comparison = '{"message":"Already processing image"}'
    for output in responses:
        if (comparison == output):
            all_good = True

    assert (all_good)

#!/bin/bash

for i in $(seq 1 100000); do
  curl -s -X POST \
    -H "Host: car-emission-model-20260820-203328-predictor.kubeflow-user-example-com.svc.cluster.local" \
    -H "Content-Type: application/json" \
    http://localhost:8081/v1/models/car-emission-model:predict \
    -d '{
      "features": [
        {"vehicle_CO": 20.17, "vehicle_CO2": 5286.11, "vehicle_NOx": 60.75, "vehicle_HC": 4.85, "vehicle_PMx": 2.01, "vehicle_speed": 0.00, "vehicle_noise": 67.11, "vehicle_angle": 346.96}
      ]
    }'
  sleep 2
done

#!/bin/sh
set -eu

monitoring=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
context=aethergrid
namespace=aethergrid-monitoring

helm repo add prometheus-community https://prometheus-community.github.io/helm-charts
helm repo add grafana-community https://grafana-community.github.io/helm-charts
helm repo update prometheus-community grafana-community

kubectl --context "$context" apply -f "$monitoring/prometheus-access.yaml"

helm upgrade --install prometheus prometheus-community/prometheus \
  --version 31.3.1 --kube-context "$context" --namespace "$namespace" --create-namespace \
  --values "$monitoring/prometheus-values.yaml" --wait --timeout 8m

kubectl --context "$context" apply -f "$monitoring/grafana-storage.yaml"

helm upgrade --install grafana grafana-community/grafana \
  --version 11.6.1 --kube-context "$context" --namespace "$namespace" \
  --values "$monitoring/grafana-values.yaml" \
  --set-file "dashboards.default.aethergrid.json=$monitoring/dashboard.json" \
  --wait --timeout 8m

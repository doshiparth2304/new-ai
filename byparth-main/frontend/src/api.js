import projectConfig from "../../config/project.json";

const { backend } = projectConfig;

const getApiUrl = () => {
  if (import.meta.env.DEV) return "/api";
  if (
    typeof window !== "undefined" &&
    window.location.hostname.endsWith(".app.github.dev")
  ) {
    const backendHostname = window.location.hostname.replace(
      /-\d+\.app\.github\.dev$/,
      `-${backend.port}.app.github.dev`
    );
    return `${window.location.protocol}//${backendHostname}/api`;
  }
  return "/api";
};

export const API = getApiUrl();
export const TILE_SIZE = projectConfig.raster.tile_size;
export const UPLOAD_CONFIG = projectConfig.upload;

import { createBrowserRouter, Navigate } from "react-router-dom";
import { App } from "./App";
import { pages } from "./navigation";
import { Overview } from "../features/overview/Overview";
import { Datasets } from "../features/datasets/Datasets";
import { Jobs } from "../features/jobs/Jobs";
import { Planned } from "../components/feedback/Planned";
export const router = createBrowserRouter([
  {
    element: <App />,
    children: [
      ...pages.map(({ path, label }) => ({
        path,
        element:
          path === "/" ? (
            <Overview />
          ) : path === "/datasets" ? (
            <Datasets />
          ) : path === "/jobs" ? (
            <Jobs />
          ) : (
            <Planned label={label} />
          ),
      })),
      { path: "*", element: <Navigate replace to="/" /> },
    ],
  },
]);

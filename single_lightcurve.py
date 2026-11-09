import matplotlib.pyplot as plt
import numpy as np
from lightcurve_functions import storeCurveData, countRatePlot, luminosityPlot

GRB = "060218"
data = storeCurveData(GRB)

countRatePlot(GRB, data)
luminosityPlot(GRB, data)
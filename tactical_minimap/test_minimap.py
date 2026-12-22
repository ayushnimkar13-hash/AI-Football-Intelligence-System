import cv2
from tactical_minimap import TacticalMinimap

minimap = TacticalMinimap()

pitch = minimap.draw_pitch()

players = {
    12: {
        "position_transformed": [30, 15],
        "team": 1
    },

    18: {
        "position_transformed": [45, 40],
        "team": 1
    },

    21: {
        "position_transformed": [70, 25],
        "team": 1
    },

    7: {
        "position_transformed": [55, 20],
        "team": 2
    },

    10: {
        "position_transformed": [80, 45],
        "team": 2
    },

    23: {
        "position_transformed": [90, 30],
        "team": 2
    }
}

referees = {
    1: {
        "position_transformed": [52.5, 34]
    }
}

minimap.draw_players(pitch, players)

minimap.draw_referees(pitch, referees)

balls = {
    1: {
        "position_transformed": [65, 28]
    }
}

minimap.draw_ball(pitch, balls)

cv2.imshow("Tactical Minimap", pitch)

cv2.waitKey(0)
cv2.destroyAllWindows()
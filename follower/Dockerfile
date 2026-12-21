ARG BUILD_FROM
FROM $BUILD_FROM
RUN apk add --no-cache python3 py3-pip \
 && pip3 install --no-cache-dir --break-system-packages "websockets>=13"
COPY follower.py /follower.py
COPY panel.html /panel.html
COPY galaxy.html /galaxy.html
COPY run.sh /run.sh
RUN chmod a+x /run.sh
CMD [ "/run.sh" ]
